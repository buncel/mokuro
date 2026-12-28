// CPU experiment only. Input is a resized monochrome crop from Pillow.
// Fuse border padding, per-channel normalization and 14x14 patch packing.
#include <cstdint>

namespace {
struct Normalization {
    float lut[3][256];
    Normalization() {
        const float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
        const float stddev[] = {0.26862954f, 0.26130258f, 0.27577711f};
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < 256; ++i)
                lut[c][i] = (i / 255.f - mean[c]) / stddev[c];
    }
};

int border_median(const uint8_t* src, int width, int height) {
    // Match NumPy's concatenated four edges, including each corner twice.
    int counts[256] = {};
    for (int x = 0; x < width; ++x) {
        ++counts[src[x]];
        ++counts[src[(height - 1) * width + x]];
    }
    for (int y = 0; y < height; ++y) {
        ++counts[src[y * width]];
        ++counts[src[(y + 1) * width - 1]];
    }
    int rank = width + height;
    int lower = 0;
    while (rank > counts[lower]) rank -= counts[lower++];
    int upper = lower;
    if (rank == counts[lower]) {
        ++upper;
        while (!counts[upper]) ++upper;
    }
    return (lower + upper) / 2;
}
}  // namespace

extern "C" int pack_ocr(const uint8_t* src, int width, int height, int cols, int rows,
                        float* patches, int32_t* row, int32_t* col) {
    if (cols <= 0 || rows <= 0 || cols > 324 || rows > 324 / cols ||
        width <= 0 || height <= 0 || width > 14 * cols || height > 14 * rows)
        return 1;
    static const Normalization norm;
    const int padding = border_median(src, width, height);
    for (int k = 0; k < rows * cols; ++k) {
        row[k] = k / cols;
        col[k] = k % cols;
        for (int y = 0; y < 14; ++y) {
            const int py = row[k] * 14 + y;
            for (int x = 0; x < 14; ++x) {
                const int px = col[k] * 14 + x;
                const int gray = px < width && py < height ? src[py * width + px] : padding;
                float* out = patches + k * 588 + y * 14 + x;
                for (int c = 0; c < 3; ++c) out[c * 196] = norm.lut[c][gray];
            }
        }
    }
    return 0;
}
