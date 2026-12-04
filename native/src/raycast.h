// Closest-hit ray casting against a triangle BVH. This is the CPU reference that the Metal raycaster
// is checked against, firing by firing.
#pragma once
#include <utility>
#include <vector>

#include "bvh.h"

struct Ray {
  V3 o, d;  // d need not be unit length; t is returned in units of |d|
};

struct Hit {
  float t;  // kInf when nothing was hit within tmax
  int id;   // caller's triangle index, -1 on a miss
};

// Moller-Trumbore, two-sided (from RayForge CUDA's trace.h).
inline float intersectTri(const Tri &t, const Ray &r, float tmax) {
  const V3 p = cross(r.d, t.e2);
  const float det = dot(t.e1, p);
  if (fabsf(det) < 1e-12f) return kInf;
  const float inv = 1.f / det;
  const V3 s = r.o - t.v0;
  const float u = dot(s, p) * inv;
  if (u < 0.f || u > 1.f) return kInf;
  const V3 q = cross(s, t.e1);
  const float v = dot(r.d, q) * inv;
  if (v < 0.f || u + v > 1.f) return kInf;
  const float dist = dot(t.e2, q) * inv;
  return (dist > 0.f && dist < tmax) ? dist : kInf;
}

// Slab test. Returns the entry distance, or kInf if the box is missed or starts beyond tmax.
inline float boxEntry(const BVHNode &b, V3 o, V3 inv, float tmax) {
  const float tx1 = (b.bmin.x - o.x) * inv.x, tx2 = (b.bmax.x - o.x) * inv.x;
  const float ty1 = (b.bmin.y - o.y) * inv.y, ty2 = (b.bmax.y - o.y) * inv.y;
  const float tz1 = (b.bmin.z - o.z) * inv.z, tz2 = (b.bmax.z - o.z) * inv.z;
  const float tnear = fmaxf(fmaxf(fminf(tx1, tx2), fminf(ty1, ty2)), fmaxf(fminf(tz1, tz2), 0.f));
  const float tfar = fminf(fminf(fmaxf(tx1, tx2), fmaxf(ty1, ty2)), fminf(fmaxf(tz1, tz2), tmax));
  return tnear <= tfar ? tnear : kInf;
}

// Stack-based traversal, nearer child first (RayForge CUDA's traverse, closest hit only).
inline Hit castRay(const std::vector<BVHNode> &nodes, const std::vector<Tri> &tris, const Ray &r, float tmax) {
  Hit hit{kInf, -1};
  float best = tmax;
  const V3 inv = v3(1.f / r.d.x, 1.f / r.d.y, 1.f / r.d.z);
  if (boxEntry(nodes[0], r.o, inv, best) == kInf) return hit;
  int stack[64];
  int sp = 0, node = 0, leaf = -1;
  while (true) {
    const BVHNode &n = nodes[node];
    if (n.count > 0) {
      for (int i = n.leftFirst; i < n.leftFirst + n.count; ++i) {
        const float t = intersectTri(tris[i], r, best);
        if (t < best) { best = t; leaf = i; }
      }
      if (sp == 0) break;
      node = stack[--sp];
      continue;
    }
    int a = n.leftFirst, b = n.leftFirst + 1;
    float da = boxEntry(nodes[a], r.o, inv, best);
    float db = boxEntry(nodes[b], r.o, inv, best);
    if (da > db) { std::swap(a, b); std::swap(da, db); }
    if (da == kInf) {
      if (sp == 0) break;
      node = stack[--sp];
    } else {
      node = a;
      if (db != kInf) stack[sp++] = b;
    }
  }
  if (leaf >= 0) hit = Hit{best, tris[leaf].id};
  return hit;
}
