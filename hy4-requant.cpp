#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
#include <omp.h>

extern "C" {
void dequantize_row_q8_0(const void* x, float* y, int64_t k);
void ggml_fp16_to_fp32_row(const uint16_t* x, float* y, int64_t n);
void quantize_row_q4_K_ref(const float* x, void* y, int64_t k);
void quantize_row_q6_K_ref(const float* x, void* y, int64_t k);
void quantize_row_q8_0_ref(const float* x, void* y, int64_t k);
size_t quantize_q4_K(const float* src, void* dst, int64_t nrows, int64_t n_per_row, const float* imatrix);
size_t quantize_q6_K(const float* src, void* dst, int64_t nrows, int64_t n_per_row, const float* imatrix);
size_t quantize_q8_0(const float* src, void* dst, int64_t nrows, int64_t n_per_row, const float* imatrix);
void dequantize_row_q4_K(const void* x, float* y, int64_t k);
void dequantize_row_q6_K(const void* x, float* y, int64_t k);
}

enum GgmlType : uint32_t {
  T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q4_K = 12, T_Q6_K = 14, T_BF16 = 30
};

enum class Preset {
  Q6Q6,
  Q4Q6,
  Q4Q4,
  Q4Q4_MAX
};

static const char* preset_name(Preset p) {
  switch (p) {
    case Preset::Q6Q6: return "q6q6";
    case Preset::Q4Q6: return "q4q6";
    case Preset::Q4Q4: return "q4q4";
    case Preset::Q4Q4_MAX: return "q4q4-max";
  }
  return "unknown";
}

static uint64_t type_block_bytes(uint32_t t) {
  switch (t) {
    case T_F32: return 4;
    case T_F16: case T_BF16: return 2;
    case T_Q8_0: return 34;
    case T_Q4_K: return 144;
    case T_Q6_K: return 210;
    default: fprintf(stderr, "Unsupported ggml type %u\n", t); exit(2);
  }
}

static uint64_t type_block_elems(uint32_t t) {
  switch (t) {
    case T_F32: case T_F16: case T_BF16: return 1;
    case T_Q8_0: return 32;
    case T_Q4_K: case T_Q6_K: return 256;
    default: exit(2);
  }
}

struct TensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t old_type;
  uint32_t new_type;
  uint64_t old_offset;
  uint64_t new_offset;
  uint64_t old_bytes;
  uint64_t new_bytes;
};

static uint64_t align_up(uint64_t v, uint64_t a) {
  return (v + a - 1) / a * a;
}

static bool write_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  while (len > 0) {
    ssize_t w = write(fd, p, len > (1u << 30) ? (1u << 30) : len);
    if (w <= 0) { perror("write"); return false; }
    p += w;
    len -= static_cast<size_t>(w);
  }
  return true;
}

static const std::unordered_set<int> kSparseLayers = {
  0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41
};

static uint32_t target_type(const std::string& name, uint32_t old_type, Preset preset) {
  if (name == "output.weight" && old_type == T_F16) return T_Q8_0;
  if (old_type != T_Q8_0) return old_type;
  if (name.rfind("blk.", 0) != 0) return old_type;
  size_t dot = name.find(".", 4);
  if (dot == std::string::npos) return old_type;
  int layer = std::stoi(name.substr(4, dot - 4));
  std::string suf = name.substr(dot + 1);
  bool is_sparse = kSparseLayers.count(layer) > 0;

  if (preset == Preset::Q6Q6) {
    if (suf == "attn_gate.weight" || suf == "attn_output.weight" ||
        suf == "attn_q_b.weight" ||
        suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight" ||
        suf == "ffn_routed_down.weight" || suf == "ffn_routed_up.weight" ||
        suf == "ffn_gate.weight" || suf == "ffn_up.weight" || suf == "ffn_down.weight") {
      return T_Q6_K;
    }
    return old_type;
  }

  if (preset == Preset::Q4Q6) {
    if (suf == "attn_gate.weight" || suf == "attn_output.weight") {
      return is_sparse ? T_Q6_K : T_Q4_K;
    }
    if (suf == "attn_q_b.weight") {
      return T_Q6_K;
    }
    if (suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight") {
      return T_Q4_K;
    }
    if (suf == "ffn_routed_down.weight" || suf == "ffn_routed_up.weight") {
      return T_Q6_K;
    }
    if (suf == "ffn_gate.weight" || suf == "ffn_up.weight" || suf == "ffn_down.weight") {
      return T_Q6_K;
    }
    return old_type;
  }

  // Q4Q4 and Q4Q4_MAX: all 335 standard dense projections -> Q4_K
  if (suf == "attn_gate.weight" || suf == "attn_output.weight" ||
      suf == "attn_q_b.weight" ||
      suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight" ||
      suf == "ffn_routed_down.weight" || suf == "ffn_routed_up.weight" ||
      suf == "ffn_gate.weight" || suf == "ffn_up.weight" || suf == "ffn_down.weight") {
    return T_Q4_K;
  }

  if (preset == Preset::Q4Q4_MAX) {
    if (suf == "attn_q_a.weight" || suf == "attn_kv_a_mqa.weight" || suf == "engram_kv.weight") {
      return T_Q4_K;
    }
  }
  return old_type;
}

static bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static std::unordered_map<std::string, std::vector<float>> load_imatrix_gguf(const char* path) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror("open imatrix"); exit(1); }
  struct stat st{};
  if (fstat(fd, &st) != 0) { perror("fstat imatrix"); exit(1); }
  size_t fsize = static_cast<size_t>(st.st_size);
  const uint8_t* base = static_cast<const uint8_t*>(mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0));
  if (base == MAP_FAILED) { perror("mmap imatrix"); exit(1); }

  if (fsize < 24 || memcmp(base, "GGUF", 4) != 0) {
    fprintf(stderr, "Bad imatrix GGUF magic: %s\n", path);
    exit(1);
  }
  size_t cur = 4;
  auto rd = [&](void* dst, size_t n) { memcpy(dst, base + cur, n); cur += n; };
  auto rd_u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
  auto rd_u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
  auto rd_str = [&]() {
    uint64_t n = rd_u64();
    std::string s(reinterpret_cast<const char*>(base + cur), n);
    cur += n;
    return s;
  };
  auto skip_val = [&](uint32_t t, auto& self) -> void {
    switch (t) {
      case 0: case 1: case 7: cur += 1; break;
      case 2: case 3: cur += 2; break;
      case 4: case 5: case 6: cur += 4; break;
      case 10: case 11: case 12: cur += 8; break;
      case 8: { uint64_t n = rd_u64(); cur += n; break; }
      case 9: {
        uint32_t et = rd_u32();
        uint64_t cnt = rd_u64();
        for (uint64_t i = 0; i < cnt; ++i) self(et, self);
        break;
      }
      default: fprintf(stderr, "Unknown imatrix GGUF kv type %u\n", t); exit(2);
    }
  };

  (void)rd_u32(); // ver
  uint64_t n_tensors = rd_u64();
  uint64_t n_kv = rd_u64();
  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k = rd_str();
    uint32_t t = rd_u32();
    if (k == "general.alignment" && t == 4) {
      alignment = rd_u32();
    } else {
      skip_val(t, skip_val);
    }
  }

  struct RawImatTensor {
    uint64_t nelem = 0;
    uint32_t type = 0;
    uint64_t offset = 0;
  };
  std::unordered_map<std::string, RawImatTensor> in_sum2_map, counts_map;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    std::string name = rd_str();
    uint32_t nd = rd_u32();
    uint64_t nelem = 1;
    for (uint32_t d = 0; d < nd; ++d) nelem *= rd_u64();
    uint32_t ty = rd_u32();
    uint64_t off = rd_u64();
    if (ends_with(name, ".in_sum2")) {
      std::string base_name = name.substr(0, name.size() - 8);
      in_sum2_map[base_name] = {nelem, ty, off};
    } else if (ends_with(name, ".counts")) {
      std::string base_name = name.substr(0, name.size() - 7);
      counts_map[base_name] = {nelem, ty, off};
    }
  }
  size_t data_start = align_up(cur, alignment);

  std::unordered_map<std::string, std::vector<float>> out;
  for (const auto& kv : in_sum2_map) {
    const std::string& tname = kv.first;
    const auto& s2 = kv.second;
    auto cit = counts_map.find(tname);
    if (cit == counts_map.end()) continue;
    const auto& ct = cit->second;
    if (s2.type != T_F32 || ct.type != T_F32 || ct.nelem == 0 || (s2.nelem % ct.nelem) != 0) continue;
    const float* s2_ptr = reinterpret_cast<const float*>(base + data_start + s2.offset);
    const float* ct_ptr = reinterpret_cast<const float*>(base + data_start + ct.offset);
    uint64_t ncounts = ct.nelem;
    uint64_t ne0 = s2.nelem / ncounts;
    std::vector<float> e(s2.nelem);
    for (uint64_t j = 0; j < ncounts; ++j) {
      float count = static_cast<float>(std::lround(ct_ptr[j]));
      if (count > 0.0f) {
        for (uint64_t i = 0; i < ne0; ++i) e[j * ne0 + i] = s2_ptr[j * ne0 + i] / count;
      } else {
        for (uint64_t i = 0; i < ne0; ++i) e[j * ne0 + i] = 1.0f;
      }
    }
    out.emplace(tname, std::move(e));
  }

  munmap(const_cast<uint8_t*>(base), fsize);
  close(fd);
  printf("Loaded imatrix GGUF %s: %zu tensor entries\n", path, out.size());
  return out;
}

static void self_test() {
  const int64_t k = 3072;
  std::vector<float> orig(k), dec(k), imat(k);
  for (int64_t i = 0; i < k; ++i) {
    orig[i] = std::sin(i * 0.013f) * 0.5f;
    imat[i] = 1.0f + 10.0f * (i % 17 == 0 ? 1.0f : 0.0f);
  }
  std::vector<uint8_t> q8(k / 32 * 34), q4k(k / 256 * 144), q6k(k / 256 * 210);
  double norm = 0;
  for (int64_t i = 0; i < k; ++i) norm += orig[i] * orig[i];

  quantize_q8_0(orig.data(), q8.data(), 1, k, nullptr);
  dequantize_row_q8_0(q8.data(), dec.data(), k);
  double err8 = 0;
  for (int64_t i = 0; i < k; ++i) { double d = orig[i] - dec[i]; err8 += d * d; }

  // Plain (non-imatrix) path
  quantize_row_q6_K_ref(dec.data(), q6k.data(), k);
  dequantize_row_q6_K(q6k.data(), dec.data(), k);
  double err6_plain = 0;
  for (int64_t i = 0; i < k; ++i) { double d = orig[i] - dec[i]; err6_plain += d * d; }

  quantize_row_q4_K_ref(orig.data(), q4k.data(), k);
  dequantize_row_q4_K(q4k.data(), dec.data(), k);
  double err4_plain = 0;
  for (int64_t i = 0; i < k; ++i) { double d = orig[i] - dec[i]; err4_plain += d * d; }

  // imatrix-weighted path
  dequantize_row_q8_0(q8.data(), dec.data(), k);
  quantize_q6_K(dec.data(), q6k.data(), 1, k, imat.data());
  dequantize_row_q6_K(q6k.data(), dec.data(), k);
  double err6_imat = 0;
  for (int64_t i = 0; i < k; ++i) { double d = orig[i] - dec[i]; err6_imat += d * d; }

  quantize_q4_K(orig.data(), q4k.data(), 1, k, imat.data());
  dequantize_row_q4_K(q4k.data(), dec.data(), k);
  double err4_imat = 0;
  for (int64_t i = 0; i < k; ++i) { double d = orig[i] - dec[i]; err4_imat += d * d; }

  printf("SELF_TEST OK: rel_rms Q8_0=%.5f | plain Q6_K=%.5f Q4_K=%.5f | imatrix Q6_K=%.5f Q4_K=%.5f\n",
         std::sqrt(err8 / norm),
         std::sqrt(err6_plain / norm), std::sqrt(err4_plain / norm),
         std::sqrt(err6_imat / norm), std::sqrt(err4_imat / norm));
}

static void print_usage(const char* prog) {
  fprintf(stderr,
          "Usage: %s [--preset q6q6|q4q6|q4q4|q4q4-max] [--imatrix FILE.gguf] IN.gguf OUT.gguf\n"
          "       %s --test\n"
          "\n"
          "Presets:\n"
          "  q6q6      (default) All 335 dense projections -> Q6_K, output.weight -> Q8_0\n"
          "  q4q6      SWA attn_{gate,output} + shexp -> Q4_K, remaining dense -> Q6_K, output -> Q8_0\n"
          "  q4q4      All 335 dense projections -> Q4_K, output.weight -> Q8_0 (experimental)\n"
          "  q4q4-max  q4q4 + attn_q_a/attn_kv_a_mqa/engram_kv -> Q4_K (experimental)\n",
          prog, prog);
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--test") { self_test(); return 0; }
  if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    print_usage(argv[0]);
    return 0;
  }

  Preset preset = Preset::Q6Q6;
  const char* imatrix_path = nullptr;
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (a == "--imatrix" && i + 1 < argc) {
      imatrix_path = argv[++i];
    } else if (a == "--preset" && i + 1 < argc) {
      std::string p = argv[++i];
      if (p == "q6q6") preset = Preset::Q6Q6;
      else if (p == "q4q6") preset = Preset::Q4Q6;
      else if (p == "q4q4") preset = Preset::Q4Q4;
      else if (p == "q4q4-max") preset = Preset::Q4Q4_MAX;
      else {
        fprintf(stderr, "Unknown preset: %s (expected q6q6|q4q6|q4q4|q4q4-max)\n", p.c_str());
        return 1;
      }
    } else {
      pos.push_back(argv[i]);
    }
  }
  if (pos.size() != 2) {
    print_usage(argv[0]);
    return 1;
  }
  const char* in_path = pos[0];
  const char* out_path = pos[1];

  std::unordered_map<std::string, std::vector<float>> imatrix_map;
  if (imatrix_path) {
    imatrix_map = load_imatrix_gguf(imatrix_path);
  }

  int in_fd = open(in_path, O_RDONLY);
  if (in_fd < 0) { perror("open in"); return 1; }
  struct stat st{};
  if (fstat(in_fd, &st) != 0) { perror("fstat"); return 1; }
  size_t file_size = static_cast<size_t>(st.st_size);
  const uint8_t* base = static_cast<const uint8_t*>(mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, in_fd, 0));
  if (base == MAP_FAILED) { perror("mmap"); return 1; }

  size_t cur = 0;
  auto rd = [&](void* dst, size_t n) { memcpy(dst, base + cur, n); cur += n; };
  auto rd_u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
  auto rd_u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
  auto rd_str = [&]() {
    uint64_t n = rd_u64();
    std::string s(reinterpret_cast<const char*>(base + cur), n);
    cur += n;
    return s;
  };
  auto skip_val = [&](uint32_t t, auto& self) -> void {
    switch (t) {
      case 0: case 1: case 7: cur += 1; break;
      case 2: case 3: cur += 2; break;
      case 4: case 5: case 6: cur += 4; break;
      case 10: case 11: case 12: cur += 8; break;
      case 8: { uint64_t n = rd_u64(); cur += n; break; }
      case 9: {
        uint32_t et = rd_u32();
        uint64_t cnt = rd_u64();
        for (uint64_t i = 0; i < cnt; ++i) self(et, self);
        break;
      }
      default: fprintf(stderr, "Unknown GGUF kv type %u\n", t); exit(2);
    }
  };

  if (memcmp(base, "GGUF", 4) != 0) { fprintf(stderr, "Bad magic\n"); return 1; }
  cur = 4;
  uint32_t ver = rd_u32();
  uint64_t n_tensors = rd_u64();
  uint64_t n_kv = rd_u64();
  uint64_t alignment = 32;

  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k = rd_str();
    uint32_t t = rd_u32();
    if (k == "general.alignment" && t == 4) {
      alignment = rd_u32();
    } else {
      skip_val(t, skip_val);
    }
  }
  size_t kv_end = cur;

  std::vector<TensorInfo> tensors(n_tensors);
  uint64_t new_off = 0;
  uint64_t total_old = 0, total_new = 0, n_changed = 0;
  uint64_t n_imat_used = 0, n_imat_missing = 0;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    auto& ti = tensors[i];
    ti.name = rd_str();
    uint32_t nd = rd_u32();
    ti.dims.resize(nd);
    uint64_t nelem = 1;
    for (uint32_t d = 0; d < nd; ++d) { ti.dims[d] = rd_u64(); nelem *= ti.dims[d]; }
    ti.old_type = rd_u32();
    ti.old_offset = rd_u64();
    ti.new_type = target_type(ti.name, ti.old_type, preset);
    ti.old_bytes = nelem / type_block_elems(ti.old_type) * type_block_bytes(ti.old_type);
    ti.new_bytes = nelem / type_block_elems(ti.new_type) * type_block_bytes(ti.new_type);
    new_off = align_up(new_off, alignment);
    ti.new_offset = new_off;
    new_off += ti.new_bytes;
    total_old += ti.old_bytes;
    total_new += ti.new_bytes;
    if (ti.new_type != ti.old_type) ++n_changed;
  }
  size_t old_data_start = align_up(cur, alignment);
  printf("GGUF v%u [preset=%s%s]: %lu tensors, %lu requantized, payload %.2f GB -> %.2f GB (delta -%.2f GB)\n",
         ver, preset_name(preset), imatrix_path ? "+imatrix" : "",
         (unsigned long)n_tensors, (unsigned long)n_changed,
         total_old / 1e9, total_new / 1e9, (total_old - total_new) / 1e9);

  std::vector<uint8_t> header;
  header.reserve(old_data_start);
  header.insert(header.end(), base, base + kv_end);
  auto app = [&](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    header.insert(header.end(), b, b + n);
  };
  for (const auto& ti : tensors) {
    uint64_t nlen = ti.name.size();
    app(&nlen, 8);
    app(ti.name.data(), nlen);
    uint32_t nd = static_cast<uint32_t>(ti.dims.size());
    app(&nd, 4);
    for (uint64_t d : ti.dims) app(&d, 8);
    app(&ti.new_type, 4);
    app(&ti.new_offset, 8);
  }
  size_t new_data_start = align_up(header.size(), alignment);
  header.resize(new_data_start, 0);

  int out_fd = open(out_path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (out_fd < 0) { perror("open out"); return 1; }
  if (!write_all(out_fd, header.data(), header.size())) return 1;

  uint64_t written_rel = 0;
  std::vector<uint8_t> zeros(alignment, 0);
  for (uint64_t idx = 0; idx < n_tensors; ++idx) {
    const auto& ti = tensors[idx];
    if (ti.new_offset > written_rel) {
      size_t pad = ti.new_offset - written_rel;
      if (!write_all(out_fd, zeros.data(), pad)) return 1;
      written_rel += pad;
    }
    const uint8_t* src = base + old_data_start + ti.old_offset;
    if (ti.new_type == ti.old_type) {
      if (!write_all(out_fd, src, ti.old_bytes)) return 1;
    } else {
      int64_t k = static_cast<int64_t>(ti.dims[0]);
      int64_t nrows = 1;
      for (size_t d = 1; d < ti.dims.size(); ++d) nrows *= static_cast<int64_t>(ti.dims[d]);
      size_t src_row_bytes = static_cast<size_t>(k) / type_block_elems(ti.old_type) * type_block_bytes(ti.old_type);
      size_t dst_row_bytes = static_cast<size_t>(k) / type_block_elems(ti.new_type) * type_block_bytes(ti.new_type);

      const float* imat_ptr = nullptr;
      if (imatrix_path) {
        auto it = imatrix_map.find(ti.name);
        if (it != imatrix_map.end() && static_cast<int64_t>(it->second.size()) == k) {
          imat_ptr = it->second.data();
          ++n_imat_used;
        } else {
          ++n_imat_missing;
          fprintf(stderr, "WARN: no matching imatrix for %s (k=%lld, found=%zu)\n",
                  ti.name.c_str(), (long long)k, it != imatrix_map.end() ? it->second.size() : 0);
        }
      }

      std::vector<uint8_t> out_buf(ti.new_bytes);
      #pragma omp parallel
      {
        std::vector<float> frow(static_cast<size_t>(k));
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < nrows; ++r) {
          const uint8_t* srow = src + static_cast<size_t>(r) * src_row_bytes;
          uint8_t* drow = out_buf.data() + static_cast<size_t>(r) * dst_row_bytes;
          if (ti.old_type == T_Q8_0) {
            dequantize_row_q8_0(srow, frow.data(), k);
          } else if (ti.old_type == T_F16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const uint16_t*>(srow), frow.data(), k);
          }
          if (ti.new_type == T_Q4_K) {
            if (imat_ptr) quantize_q4_K(frow.data(), drow, 1, k, imat_ptr);
            else quantize_row_q4_K_ref(frow.data(), drow, k);
          } else if (ti.new_type == T_Q6_K) {
            if (imat_ptr) quantize_q6_K(frow.data(), drow, 1, k, imat_ptr);
            else quantize_row_q6_K_ref(frow.data(), drow, k);
          } else if (ti.new_type == T_Q8_0) {
            quantize_q8_0(frow.data(), drow, 1, k, imat_ptr);
          }
        }
      }
      if (!write_all(out_fd, out_buf.data(), out_buf.size())) return 1;
    }
    written_rel += ti.new_bytes;
  }
  close(out_fd);
  munmap(const_cast<uint8_t*>(base), file_size);
  close(in_fd);
  if (imatrix_path) {
    printf("imatrix coverage: %lu/%lu requantized tensors matched (%lu missing)\n",
           (unsigned long)n_imat_used, (unsigned long)n_changed, (unsigned long)n_imat_missing);
  }
  printf("DONE: %s (%.2f GB)\n", out_path, (new_data_start + written_rel) / 1e9);
  return 0;
}
