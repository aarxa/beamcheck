// Free-space counts for scene cleaning: how many real beams went through each triangle.
//
//   carve_cpu --tris tris.npy --rays a.npy[,b.npy,...] --out PREFIX [--gap 0.15] [--off-plane 0.1] [--threads N]
//
// tris.npy  float32 (N, 3, 3)
// rays      float32 (M, 7): origin xyz, unit direction xyz, measured range r
// A beam passes through a triangle when it crosses it closer than r - gap, and its measured end point is more
// than off-plane metres from the triangle's plane (so a beam grazing a surface does not count against it).
// For each rays file i, writes PREFIX_<i>_id.npy and PREFIX_<i>_n.npy (int32): triangles crossed at least once,
// and how many beams crossed each.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>

#include "npy.h"
#include "raycast.h"

inline V3 normalize(V3 a) { return a * (1.f / sqrtf(dot(a, a))); }

// Every triangle crossed before tstop (same traversal as castRay, without shrinking the interval).
template <class F>
inline void crossings(const std::vector<BVHNode> &nodes, const std::vector<Tri> &tris, const Ray &r, float tstop,
                      F &&visit) {
  const V3 inv = v3(1.f / r.d.x, 1.f / r.d.y, 1.f / r.d.z);
  if (boxEntry(nodes[0], r.o, inv, tstop) == kInf) return;
  int stack[128];
  int sp = 0, node = 0;
  while (true) {
    const BVHNode &n = nodes[node];
    if (n.count > 0) {
      for (int i = n.leftFirst; i < n.leftFirst + n.count; ++i) {
        const float t = intersectTri(tris[i], r, tstop);
        if (t < tstop) visit(i);
      }
    } else {
      const int a = n.leftFirst, b = n.leftFirst + 1;
      const bool ha = boxEntry(nodes[a], r.o, inv, tstop) != kInf, hb = boxEntry(nodes[b], r.o, inv, tstop) != kInf;
      if (ha && hb) { stack[sp++] = b; node = a; continue; }
      if (ha) { node = a; continue; }
      if (hb) { node = b; continue; }
    }
    if (sp == 0) break;
    node = stack[--sp];
  }
}

static std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> out;
  size_t p = 0;
  for (size_t q; (q = s.find(',', p)) != std::string::npos; p = q + 1) out.push_back(s.substr(p, q - p));
  out.push_back(s.substr(p));
  return out;
}

int main(int argc, char **argv) {
  std::string trisPath, raysList, out;
  float gap = 0.15f, offPlane = 0.1f;
  int threads = (int)std::thread::hardware_concurrency();
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--tris") trisPath = next();
    else if (a == "--rays") raysList = next();
    else if (a == "--out") out = next();
    else if (a == "--gap") gap = std::stof(next());
    else if (a == "--off-plane") offPlane = std::stof(next());
    else if (a == "--threads") threads = std::stoi(next());
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (trisPath.empty() || raysList.empty() || out.empty()) {
    std::fprintf(stderr, "usage: carve_cpu --tris tris.npy --rays a.npy[,b.npy] --out PREFIX [--gap M] [--off-plane M]\n");
    return 2;
  }
  try {
    const NpyArray T = readNpy(trisPath);
    if (T.descr != "<f4" || T.shape.size() != 3 || T.shape[1] != 3 || T.shape[2] != 3)
      throw std::runtime_error("tris must be float32 (N, 3, 3)");
    const float *tv = T.as<float>();
    const size_t nt = T.shape[0];
    std::vector<Tri> tris(nt);
    for (size_t i = 0; i < nt; ++i) {
      const float *p = tv + 9 * i;
      const V3 a = v3(p[0], p[1], p[2]), b = v3(p[3], p[4], p[5]), c = v3(p[6], p[7], p[8]);
      tris[i] = Tri{a, b - a, c - a, (int)i};
    }
    BVHStats stats;
    std::vector<BVHNode> nodes = buildBVH(tris, SplitMethod::SAH, &stats);
    if (stats.maxDepth >= 120) throw std::runtime_error("BVH deeper than the traversal stack");
    std::vector<V3> normal(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) normal[i] = normalize(cross(tris[i].e1, tris[i].e2));
    std::fprintf(stderr, "%zu triangles, BVH %d nodes, depth %d, built in %.2f s\n", nt, stats.nodes, stats.maxDepth,
                 stats.buildSeconds);

    std::vector<std::atomic<int32_t>> count(nt);
    const auto files = split(raysList);
    for (size_t f = 0; f < files.size(); ++f) {
      const NpyArray R = readNpy(files[f]);
      if (R.descr != "<f4" || R.shape.size() != 2 || R.shape[1] != 7)
        throw std::runtime_error("rays must be float32 (M, 7)");
      for (auto &c : count) c.store(0, std::memory_order_relaxed);
      const size_t m = R.shape[0];
      const float *rv = R.as<float>();
      std::atomic<size_t> next{0};
      const auto t0 = std::chrono::steady_clock::now();
      auto work = [&]() {
        for (size_t s; (s = next.fetch_add(4096)) < m;) {
          for (size_t i = s; i < std::min(m, s + 4096); ++i) {
            const float *p = rv + 7 * i;
            const Ray ray{v3(p[0], p[1], p[2]), v3(p[3], p[4], p[5])};
            const float r = p[6];
            if (!(r > gap)) continue;
            const V3 end = ray.o + ray.d * r;
            crossings(nodes, tris, ray, r - gap, [&](int k) {
              if (fabsf(dot(end - tris[k].v0, normal[k])) > offPlane)
                count[tris[k].id].fetch_add(1, std::memory_order_relaxed);
            });
          }
        }
      };
      std::vector<std::thread> pool;
      for (int k = 0; k < std::max(1, threads); ++k) pool.emplace_back(work);
      for (auto &th : pool) th.join();
      std::vector<int32_t> ids, ns;
      for (size_t i = 0; i < nt; ++i) {
        const int32_t c = count[i].load(std::memory_order_relaxed);
        if (c) { ids.push_back((int32_t)i); ns.push_back(c); }
      }
      const std::string pre = out + "_" + std::to_string(f);
      writeNpy(pre + "_id.npy", "<i4", {ids.size()}, ids.data(), ids.size() * sizeof(int32_t));
      writeNpy(pre + "_n.npy", "<i4", {ns.size()}, ns.data(), ns.size() * sizeof(int32_t));
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "%s: %zu beams in %.2f s, %zu triangles crossed\n", files[f].c_str(), m, sec, ids.size());
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
