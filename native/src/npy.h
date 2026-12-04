// Minimal .npy reader and writer: little-endian float32 / int32 arrays in C order, which is all the
// Python side exchanges with the raycasters.
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

struct NpyArray {
  std::string descr;           // e.g. "<f4"
  std::vector<size_t> shape;
  std::vector<char> data;
  size_t count() const {
    size_t n = 1;
    for (size_t s : shape) n *= s;
    return n;
  }
  template <class T> const T *as() const { return reinterpret_cast<const T *>(data.data()); }
};

inline NpyArray readNpy(const std::string &path) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[8];
  if (std::fread(magic, 1, 8, f) != 8 || std::string(magic + 1, 5) != "NUMPY")
    throw std::runtime_error(path + " is not a .npy file");
  uint32_t hlen = 0;
  if (magic[6] == 1) {
    uint16_t h16;
    if (std::fread(&h16, 2, 1, f) != 1) throw std::runtime_error("bad header in " + path);
    hlen = h16;
  } else if (std::fread(&hlen, 4, 1, f) != 1) {
    throw std::runtime_error("bad header in " + path);
  }
  std::string header(hlen, ' ');
  if (std::fread(&header[0], 1, hlen, f) != hlen) throw std::runtime_error("bad header in " + path);
  NpyArray a;
  auto field = [&](const std::string &key) {
    size_t p = header.find("'" + key + "'");
    if (p == std::string::npos) throw std::runtime_error("no " + key + " in " + path);
    return header.substr(header.find(':', p) + 1);
  };
  std::string d = field("descr");
  a.descr = d.substr(d.find('\'') + 1, 3);
  if (field("fortran_order").find("True") < field("fortran_order").find(','))
    throw std::runtime_error(path + " is Fortran-ordered");
  std::string s = field("shape");
  s = s.substr(s.find('(') + 1, s.find(')') - s.find('(') - 1);
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (tok.find_first_of("0123456789") != std::string::npos) a.shape.push_back(std::stoull(tok));
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  const size_t item = std::stoi(a.descr.substr(2));
  a.data.resize(a.count() * item);
  if (std::fread(a.data.data(), 1, a.data.size(), f) != a.data.size())
    throw std::runtime_error(path + " is truncated");
  std::fclose(f);
  return a;
}

inline void writeNpy(const std::string &path, const std::string &descr, const std::vector<size_t> &shape,
                     const void *data, size_t bytes) {
  std::string sh = "(";
  for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
  sh += ")";
  std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
  while ((10 + header.size() + 1) % 64) header += ' ';
  header += '\n';
  FILE *f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
  const uint16_t hlen = (uint16_t)header.size();
  std::fwrite(magic, 1, 8, f);
  std::fwrite(&hlen, 2, 1, f);
  std::fwrite(header.data(), 1, header.size(), f);
  std::fwrite(data, 1, bytes, f);
  std::fclose(f);
}
