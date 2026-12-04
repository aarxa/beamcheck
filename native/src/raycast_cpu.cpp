// CPU reference raycaster.
//
//   raycast_cpu --tris tris.npy --rays rays.npy --out hits [--tmax 200] [--threads N]
//
// tris.npy  float32 (N, 3, 3): triangle vertices
// rays.npy  float32 (M, 6):    origin xyz, direction xyz (unit length, so t is a range in metres)
// writes    hits_t.npy  float32 (M,): range to the closest hit, inf on a miss
//           hits_id.npy int32 (M,):   triangle index, -1 on a miss
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>

#include "npy.h"
#include "raycast.h"

int main(int argc, char **argv) {
  std::string trisPath, raysPath, out;
  float tmax = 200.f;
  int threads = (int)std::thread::hardware_concurrency();
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--tris") trisPath = next();
    else if (a == "--rays") raysPath = next();
    else if (a == "--out") out = next();
    else if (a == "--tmax") tmax = std::stof(next());
    else if (a == "--threads") threads = std::stoi(next());
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (trisPath.empty() || raysPath.empty() || out.empty()) {
    std::fprintf(stderr, "usage: raycast_cpu --tris tris.npy --rays rays.npy --out PREFIX [--tmax M] [--threads N]\n");
    return 2;
  }
  try {
    const NpyArray T = readNpy(trisPath), R = readNpy(raysPath);
    if (T.descr != "<f4" || T.shape.size() != 3 || T.shape[1] != 3 || T.shape[2] != 3)
      throw std::runtime_error("tris must be float32 (N, 3, 3)");
    if (R.descr != "<f4" || R.shape.size() != 2 || R.shape[1] != 6)
      throw std::runtime_error("rays must be float32 (M, 6)");
    const float *tv = T.as<float>();
    std::vector<Tri> tris(T.shape[0]);
    for (size_t i = 0; i < tris.size(); ++i) {
      const float *p = tv + 9 * i;
      const V3 a = v3(p[0], p[1], p[2]), b = v3(p[3], p[4], p[5]), c = v3(p[6], p[7], p[8]);
      tris[i] = Tri{a, b - a, c - a, (int)i};
    }
    BVHStats stats;
    std::vector<BVHNode> nodes = buildBVH(tris, SplitMethod::SAH, &stats);

    const size_t m = R.shape[0];
    const float *rv = R.as<float>();
    std::vector<float> t(m);
    std::vector<int32_t> id(m);
    std::atomic<size_t> next{0};
    const size_t batch = 4096;
    const auto t0 = std::chrono::steady_clock::now();
    auto work = [&]() {
      for (size_t s; (s = next.fetch_add(batch)) < m;) {
        for (size_t i = s; i < std::min(m, s + batch); ++i) {
          const float *p = rv + 6 * i;
          const Hit h = castRay(nodes, tris, Ray{v3(p[0], p[1], p[2]), v3(p[3], p[4], p[5])}, tmax);
          t[i] = h.id >= 0 ? h.t : std::numeric_limits<float>::infinity();
          id[i] = h.id;
        }
      }
    };
    std::vector<std::thread> pool;
    for (int k = 0; k < std::max(1, threads); ++k) pool.emplace_back(work);
    for (auto &th : pool) th.join();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    writeNpy(out + "_t.npy", "<f4", {m}, t.data(), m * sizeof(float));
    writeNpy(out + "_id.npy", "<i4", {m}, id.data(), m * sizeof(int32_t));
    std::fprintf(stderr, "%zu triangles, BVH %d nodes in %.2f s; %zu rays in %.3f s (%.1f Mrays/s, %d threads)\n",
                 tris.size(), stats.nodes, stats.buildSeconds, m, sec, m / sec / 1e6, threads);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
