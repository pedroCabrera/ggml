#include "conv2d-deform.cuh"
#include "convert.cuh"
#include <inttypes.h>
#include <cstdio>
#include <cstdlib>

// Structure to hold deformable convolution parameters
struct deform_conv_params {
    const int64_t IW, IH;        // input width, height
    const int64_t OW, OH;        // output width, height
    const int64_t KW, KH;        // kernel width, height
    const int64_t ST_X, ST_Y;    // stride X, Y
    const int64_t PD_X, PD_Y;    // padding X, Y
    const int64_t DL_X, DL_Y;    // dilation X, Y (typically 1)
    const int64_t IC, OC;        // input channels, output channels
    const int64_t B;             // batch size
    const int64_t TOTAL;         // total output elements
    // byte strides for tensors (nb[*])
    int64_t X_nb0, X_nb1, X_nb2, X_nb3;
    int64_t K_nb0, K_nb1, K_nb2, K_nb3;
    int64_t OFF_nb0, OFF_nb1, OFF_nb2, OFF_nb3;
    int64_t MASK_nb0, MASK_nb1, MASK_nb2, MASK_nb3;
    int64_t Y_nb0, Y_nb1, Y_nb2, Y_nb3;
    int has_mask;
    // offset channel order control: 1 => (x,y) per position; 0 => (y,x) default
    int off_order_xy;
    // scale offsets by dilation factors: 1 => multiply by DL_X/DL_Y, 0 => no scaling
    int scale_off;
    // boundary mode: 0 reflect-edge, 1 clamp-edge, 2 zero (default to zero to match CPU)
    int boundary_mode;
    // kernel position flatten order: 0 => row-major (ky*KW + kx), 1 => col-major (kx*KH + ky)
    int pos_col_major;
};

__device__ __forceinline__ int64_t max64(int64_t a, int64_t b) {
    return (a > b) ? a : b;
}

__device__ __forceinline__ int64_t min64(int64_t a, int64_t b) {
    return (a < b) ? a : b;
}

// Bilinear interpolation with boundary handling
__device__ __forceinline__ float bilinear_interpolate(
    const char * __restrict__ input_bytes,
    float x, float y,
    int64_t IW, int64_t IH,
    int64_t c, int64_t n,
    int64_t nb0, int64_t nb1, int64_t nb2, int64_t nb3) {
    // Helper: integer reflect with edge duplication
    auto reflect_index_edge = [](int i, int64_t L) {
        if (L <= 1) return 0;
        int period = int(2 * L);
        int m = i % period;
        if (m < 0) m += period;
        if (m >= L) m = period - 1 - m;
        return m;
    };

    // Get floor coordinates in source space (can be out-of-bounds)
    int x0 = __float2int_rd(x);
    int y0 = __float2int_rd(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    
    // Get fractional parts
    float wx1 = x - x0;
    float wy1 = y - y0;
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;
    
    // Address calculation with boundary handling
    float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
    // Precompute whether neighbors are in-bounds
    bool in00 = (x0 >= 0 && x0 < IW && y0 >= 0 && y0 < IH);
    bool in01 = (x1 >= 0 && x1 < IW && y0 >= 0 && y0 < IH);
    bool in10 = (x0 >= 0 && x0 < IW && y1 >= 0 && y1 < IH);
    bool in11 = (x1 >= 0 && x1 < IW && y1 >= 0 && y1 < IH);

    // Select behavior by boundary mode via constant memory flag baked into kernel via inline parameter checks
    // 0 reflect-edge, 1 clamp-edge, 2 zero
    // Note: we can't access P here; callers choose which variant via nb3 negative to signal mode is stored after nb3
    // To keep simple, we will use reflect-edge/clamp-edge/zero chosen per-call via global device variables would be complex.
    // Instead, we default to reflect-edge in this helper and implement clamp/zero by clamping/checking before deref.
    // Clamp indices for clamp-edge path
    int cx0 = x0 < 0 ? 0 : (x0 >= IW ? (int)IW - 1 : x0);
    int cx1 = x1 < 0 ? 0 : (x1 >= IW ? (int)IW - 1 : x1);
    int cy0 = y0 < 0 ? 0 : (y0 >= IH ? (int)IH - 1 : y0);
    int cy1 = y1 < 0 ? 0 : (y1 >= IH ? (int)IH - 1 : y1);

    // Default reflect-edge per-neighbor mapping
    int rx0 = reflect_index_edge(x0, IW);
    int rx1 = reflect_index_edge(x1, IW);
    int ry0 = reflect_index_edge(y0, IH);
    int ry1 = reflect_index_edge(y1, IH);

    // Load values for each mode by toggling which coords and whether to zero out
    // Mode is selected by encoding into nb3 sign: if nb3 < 0 => clamp-edge; if nb2 < 0 => zero; else reflect-edge
    // This is a hack to pass mode without changing signature; works because nb* are byte strides and positive in normal cases.
    int mode = 0;
    if (nb3 < 0) mode = 1; // clamp-edge
    if (nb2 < 0) mode = 2; // zero
    if (mode == 0) {
        // reflect-edge
        const float *p00 = reinterpret_cast<const float *>(input_bytes + rx0*nb0 + ry0*nb1 + c*llabs(nb2) + n*llabs(nb3));
        const float *p01 = reinterpret_cast<const float *>(input_bytes + rx1*nb0 + ry0*nb1 + c*llabs(nb2) + n*llabs(nb3));
        const float *p10 = reinterpret_cast<const float *>(input_bytes + rx0*nb0 + ry1*nb1 + c*llabs(nb2) + n*llabs(nb3));
        const float *p11 = reinterpret_cast<const float *>(input_bytes + rx1*nb0 + ry1*nb1 + c*llabs(nb2) + n*llabs(nb3));
        v00 = *p00; v01 = *p01; v10 = *p10; v11 = *p11;
    } else if (mode == 1) {
        // clamp-edge
        const float *p00 = reinterpret_cast<const float *>(input_bytes + cx0*nb0 + cy0*nb1 + c*llabs(nb2) + n*llabs(nb3));
        const float *p01 = reinterpret_cast<const float *>(input_bytes + cx1*nb0 + cy0*nb1 + c*llabs(nb2) + n*llabs(nb3));
        const float *p10 = reinterpret_cast<const float *>(input_bytes + cx0*nb0 + cy1*nb1 + c*llabs(nb2) + n*llabs(nb3));
        const float *p11 = reinterpret_cast<const float *>(input_bytes + cx1*nb0 + cy1*nb1 + c*llabs(nb2) + n*llabs(nb3));
        v00 = *p00; v01 = *p01; v10 = *p10; v11 = *p11;
    } else {
        // zero
        if (in00) v00 = *reinterpret_cast<const float *>(input_bytes + x0*nb0 + y0*nb1 + c*llabs(nb2) + n*llabs(nb3));
        if (in01) v01 = *reinterpret_cast<const float *>(input_bytes + x1*nb0 + y0*nb1 + c*llabs(nb2) + n*llabs(nb3));
        if (in10) v10 = *reinterpret_cast<const float *>(input_bytes + x0*nb0 + y1*nb1 + c*llabs(nb2) + n*llabs(nb3));
        if (in11) v11 = *reinterpret_cast<const float *>(input_bytes + x1*nb0 + y1*nb1 + c*llabs(nb2) + n*llabs(nb3));
    }
    
    float val = wy0 * (wx0 * v00 + wx1 * v01) +
                wy1 * (wx0 * v10 + wx1 * v11);
    
    return val;
}

// Deformable convolution kernel
// Processes one output element per thread
template <typename T>
static __global__ void conv2d_deform_kernel(
    const float * __restrict__ input,     // device pointer
    const T * __restrict__ kernel,        // device pointer
    const float * __restrict__ offset,    // device pointer
    const float * __restrict__ mask,      // device pointer (optional)
    float * __restrict__ output,          // device pointer
    const deform_conv_params P) {
    
    const int64_t global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= P.TOTAL) {
        return;
    }
    
    // Unpack global index to (batch, out_channel, out_y, out_x)
    // Index order: [B, OC, OH, OW]
    int64_t out_x = global_idx % P.OW;
    int64_t out_y = (global_idx / P.OW) % P.OH;
    int64_t out_c = (global_idx / (P.OW * P.OH)) % P.OC;
    int64_t batch = global_idx / (P.OW * P.OH * P.OC);
    
    float acc = 0.0f;
    
    // Compute pixel coordinate in output space (for offset/mask indexing)
    // base pointers as bytes for stride-aware addressing
    const char *Xb   = reinterpret_cast<const char *>(input);
    const char *Kb   = reinterpret_cast<const char *>(kernel);
    const char *OFFb = reinterpret_cast<const char *>(offset);
    const char *Mb   = reinterpret_cast<const char *>(mask);
    char *Yb         = reinterpret_cast<char *>(output);

    // Iterate over input channels
    for (int64_t in_c = 0; in_c < P.IC; ++in_c) {
        // Iterate over kernel
        for (int64_t ky = 0; ky < P.KH; ++ky) {
            for (int64_t kx = 0; kx < P.KW; ++kx) {
                // Calculate base input coordinate
                float in_x_base = (float)(out_x * P.ST_X + kx * P.DL_X - P.PD_X);
                float in_y_base = (float)(out_y * P.ST_Y + ky * P.DL_Y - P.PD_Y);
                
                // Load offset for this kernel position
                // offset tensor layout: [OW, OH, 2*KW*KH, B] but accessed as:
                // off_patch = offset->data + dst_coord
                // off_patch[(2*kernel_pos + 0) * (OW*OH)]  = offset_y
                // off_patch[(2*kernel_pos + 1) * (OW*OH)]  = offset_x
                // With batch offset at end: + batch * (OW * OH * 2*KW*KH)
                // Note: CPU/Vulkan implementations use (y, x) channel order for each kernel_pos.
                
                // kernel_pos in row-major order within the kernel window
                int64_t kernel_pos = P.pos_col_major ? (kx * P.KH + ky) : (ky * P.KW + kx);
                // Read offsets via byte strides: off[x, y, 2*pos+{0,1}, n]
                const float *off_a = reinterpret_cast<const float *>(OFFb + out_x*P.OFF_nb0 + out_y*P.OFF_nb1 + (2*kernel_pos + 0)*P.OFF_nb2 + batch*P.OFF_nb3);
                const float *off_b = reinterpret_cast<const float *>(OFFb + out_x*P.OFF_nb0 + out_y*P.OFF_nb1 + (2*kernel_pos + 1)*P.OFF_nb2 + batch*P.OFF_nb3);
                float offset_x = P.off_order_xy ? *off_a : *off_b; // xy => a is x, else a is y
                float offset_y = P.off_order_xy ? *off_b : *off_a;
                
                // Calculate final sampling position with offset
                // Do NOT scale offsets by dilation; upstream already accounts for kernel spacing
                float in_x = in_x_base + (P.scale_off ? offset_x * (float)P.DL_X : offset_x);
                float in_y = in_y_base + (P.scale_off ? offset_y * (float)P.DL_Y : offset_y);
                
                // Bilinear interpolation at offset position
                // Encode boundary mode into nb2/nb3 signs for the helper
                int64_t nb2 = P.X_nb2;
                int64_t nb3 = P.X_nb3;
                if (P.boundary_mode == 1) nb3 = -nb3;      // clamp-edge: mark nb3 negative
                else if (P.boundary_mode == 2) nb2 = -nb2;  // zero: mark nb2 negative
                float input_val = bilinear_interpolate(
                    Xb, in_x, in_y, P.IW, P.IH, in_c, batch, P.X_nb0, P.X_nb1, nb2, nb3);
                
                // Load kernel value
                // kernel layout: [KW, KH, IC, OC]
                // Row-major index for [d0=KW, d1=KH, d2=IC, d3=OC]:
                // idx = kx + ky*KW + in_c*KW*KH + out_c*KW*KH*IC
                const T *kptr = reinterpret_cast<const T *>(Kb + kx*P.K_nb0 + ky*P.K_nb1 + in_c*P.K_nb2 + out_c*P.K_nb3);
                T kernel_val = *kptr;
                
                // Load mask value if provided
                // mask layout: [OW, OH, KW*KH, B]
                // mask[pixel_idx + kernel_pos * (OW*OH) + batch * (OW*OH*KW*KH)]
                float w = 1.0f;
                if (P.has_mask && Mb != nullptr) {
                    const float *mptr = reinterpret_cast<const float *>(Mb + out_x*P.MASK_nb0 + out_y*P.MASK_nb1 + kernel_pos*P.MASK_nb2 + batch*P.MASK_nb3);
                    w = *mptr;
                }
                
                // Accumulate: input * kernel * mask
                acc += input_val * ggml_cuda_cast<float>(kernel_val) * w;
            }
        }
    }
    
    // Store result
    // output layout must match unpacking: idx = out_x + out_y*OW + out_c*OW*OH + batch*OW*OH*OC
    float *out_ptr = reinterpret_cast<float *>(Yb + out_x*P.Y_nb0 + out_y*P.Y_nb1 + out_c*P.Y_nb2 + batch*P.Y_nb3);
    *out_ptr = acc;
}

// Wrapper for F32 kernel
static void conv2d_deform_cuda_f32(
    const float * X_D,
    const float * K_D,
    const float * offset_D,
    const float * mask_D,
    float * Y_D,
    const deform_conv_params P,
    cudaStream_t st) {
    
    const int blocks = (P.TOTAL + CUDA_CONV2D_DEFORM_BLOCK_SIZE - 1) / CUDA_CONV2D_DEFORM_BLOCK_SIZE;
    conv2d_deform_kernel<float><<<blocks, CUDA_CONV2D_DEFORM_BLOCK_SIZE, 0, st>>>(
        X_D, K_D, offset_D, mask_D, Y_D, P);
}

// Wrapper for F16 kernel
static void conv2d_deform_cuda_f16(
    const float * X_D,
    const half * K_D,
    const float * offset_D,
    const float * mask_D,
    float * Y_D,
    const deform_conv_params P,
    cudaStream_t st) {
    
    const int blocks = (P.TOTAL + CUDA_CONV2D_DEFORM_BLOCK_SIZE - 1) / CUDA_CONV2D_DEFORM_BLOCK_SIZE;
    conv2d_deform_kernel<half><<<blocks, CUDA_CONV2D_DEFORM_BLOCK_SIZE, 0, st>>>(
        X_D, K_D, offset_D, mask_D, Y_D, P);
}

void ggml_cuda_op_conv2d_deform(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];   // [IC, KW, KH, OC] or permuted
    const ggml_tensor * input = dst->src[1];    // [IC, IW, IH, B] or permuted
    const ggml_tensor * offset = dst->src[2];   // [OW, OH, 2*KW*KH, B] permuted WHCN
    const ggml_tensor * mask = dst->src[3];     // [OW, OH, KW*KH, B] permuted WHCN (optional)
    
    float * K_D = (float *)kernel->data;
    const float * X_D = (const float *)input->data;
    const float * offset_D = (const float *)offset->data;
    const float * mask_D = mask ? (const float *)mask->data : nullptr;
    float * Y_D = (float *)dst->data;
    
    // Validate pointers
    GGML_ASSERT(K_D != nullptr && "kernel data is null");
    GGML_ASSERT(X_D != nullptr && "input data is null");
    GGML_ASSERT(offset_D != nullptr && "offset data is null");
    GGML_ASSERT(Y_D != nullptr && "output data is null");
    
    // (removed verbose tensor dimension prints)
    
    // Note: We assume contiguous or contiguous_channels layout
    // This assumes tensors are laid out as described in ggml_conv_2d_deform comments
    
    GGML_ASSERT(kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_F32);
    
    // Same number of input channels
    GGML_ASSERT(input->ne[2] == kernel->ne[2]);
    
    cudaStream_t st = ctx.stream();
    
    const int32_t * p = (const int32_t *)dst->op_params;
    const int ST_X = p[0];   // stride_x
    const int ST_Y = p[1];   // stride_y
    const int PD_X = p[2];   // padding_x
    const int PD_Y = p[3];   // padding_y
    const int DL_X = p[4];   // dilation_x
    const int DL_Y = p[5];   // dilation_y
    
    // Determine tensor layout from contiguity
    bool is_contiguous = ggml_is_contiguous(input) && ggml_is_contiguous(kernel);
    
    if (!is_contiguous) {
        // Non-contiguous: assumes contiguous_channels (WHCN layout for output)
        // Input, kernel, offset, mask all should be contiguous_channels
        GGML_ASSERT(ggml_is_contiguous_channels(input));
        GGML_ASSERT(ggml_is_contiguous_channels(kernel));
        GGML_ASSERT(ggml_is_contiguous_channels(offset));
        GGML_ASSERT(!mask || ggml_is_contiguous_channels(mask) || mask->ne[2] == 1);
    }
    
    // Tensor dimensions
    const int IW = input->ne[0];   // input_w
    const int IH = input->ne[1];   // input_h
    const int OW = dst->ne[0];     // output_w
    const int OH = dst->ne[1];     // output_h
    const int KW = kernel->ne[0];  // kernel_w
    const int KH = kernel->ne[1];  // kernel_h
    const int IC = kernel->ne[2];  // input_channels (from kernel tensor)
    const int OC = kernel->ne[3];  // output_channels
    const int B = input->ne[3];    // batch
    
    const int64_t total = B * OC * OH * OW;
    deform_conv_params params = {
        IW, IH, OW, OH, KW, KH, ST_X, ST_Y, PD_X, PD_Y, DL_X, DL_Y, IC, OC, B, total,
        // X nb[*]
        (int64_t)input->nb[0], (int64_t)input->nb[1], (int64_t)input->nb[2], (int64_t)input->nb[3],
        // K nb[*]
        (int64_t)kernel->nb[0], (int64_t)kernel->nb[1], (int64_t)kernel->nb[2], (int64_t)kernel->nb[3],
        // OFF nb[*]
        (int64_t)offset->nb[0], (int64_t)offset->nb[1], (int64_t)offset->nb[2], (int64_t)offset->nb[3],
        // MASK nb[*] (handle nullptr later)
        (int64_t)(mask ? mask->nb[0] : 0), (int64_t)(mask ? mask->nb[1] : 0), (int64_t)(mask ? mask->nb[2] : 0), (int64_t)(mask ? mask->nb[3] : 0),
        // Y nb[*]
        (int64_t)dst->nb[0], (int64_t)dst->nb[1], (int64_t)dst->nb[2], (int64_t)dst->nb[3],
        mask != nullptr, // has_mask
        0,               // off_order_xy
        0,               // scale_off
        2,               // boundary_mode (default zero padding)
        0                // pos_col_major
    };

    // (removed VISP_DEBUG_DEFORM plumbing)

    // Offset order control: VISP_DEFORM_OFF_ORDER=xy|yx (default yx)
    if (const char * ord = std::getenv("VISP_DEFORM_OFF_ORDER")) {
        if (ord[0] == 'x' || ord[0] == 'X') {
            params.off_order_xy = 1;
        }
    }

    // Offset scaling control: VISP_DEFORM_SCALE_OFF=1 enables scaling by dilation
    if (const char * scl = std::getenv("VISP_DEFORM_SCALE_OFF")) {
        if (scl[0] == '1' || scl[0] == 'T' || scl[0] == 't' || scl[0] == 'Y' || scl[0] == 'y') {
            params.scale_off = 1;
        }
    }

    // Boundary mode control: VISP_DEFORM_BOUNDARY=reflect|clamp|zero
    if (const char * bnd = std::getenv("VISP_DEFORM_BOUNDARY")) {
        if (bnd[0] == 'c' || bnd[0] == 'C') params.boundary_mode = 1;
        else if (bnd[0] == 'z' || bnd[0] == 'Z') params.boundary_mode = 2;
        else params.boundary_mode = 0; // reflect-edge
    }

    // Kernel position flatten order: VISP_DEFORM_POS_ORDER=row|col (default row)
    if (const char * po = std::getenv("VISP_DEFORM_POS_ORDER")) {
        if (po[0] == 'c' || po[0] == 'C') params.pos_col_major = 1;
    }
    
    // No kernel launch debug prints
    
    if (kernel->type == GGML_TYPE_F16) {
        conv2d_deform_cuda_f16(X_D, (half *)K_D, offset_D, mask_D, Y_D, params, st);
    } else {
        conv2d_deform_cuda_f32(X_D, K_D, offset_D, mask_D, Y_D, params, st);
    }
    
    // Synchronize after kernel and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in conv2d_deform kernel: %s\n", cudaGetErrorString(err));
        GGML_ASSERT(false && "CUDA kernel execution failed");
    }

    // (debug record collection removed)
}
