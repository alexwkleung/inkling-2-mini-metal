ggml_metal_device_init: tensor API disabled for pre-M5 and pre-A19 devices
ggml_metal_library_init: using embedded metal library
ggml_metal_library_compile_all: compiled 'fa_aux' library in 0.002 sec
ggml_metal_library_compile_all: compiled 'fa_f16' library in 0.002 sec
ggml_metal_library_compile_all: compiled 'fa_f32' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'fa_q4_0' library in 0.005 sec
ggml_metal_library_compile_all: compiled 'fa_q4_1' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'fa_q5_0' library in 0.014 sec
ggml_metal_library_compile_all: compiled 'fa_q5_1' library in 0.016 sec
ggml_metal_library_compile_all: compiled 'fa_q8_0' library in 0.004 sec
ggml_metal_library_compile_all: compiled 'fa_tensor' library in 0.002 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f16' library in 0.004 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f32' library in 0.016 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_0' library in 0.016 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_1' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_0' library in 0.010 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_1' library in 0.011 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q8_0' library in 0.009 sec
ggml_metal_library_compile_all: compiled 'mul_mv' library in 0.014 sec
ggml_metal_library_compile_all: compiled 'mul_mv_mma' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'mul_mm' library in 0.005 sec
ggml_metal_library_compile_all: compiled 'mul_mm_tensor' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'quantize' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'softmax' library in 0.015 sec
ggml_metal_library_compile_all: compiled 'norm' library in 0.015 sec
ggml_metal_library_compile_all: compiled 'unary' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'binbcast' library in 0.002 sec
ggml_metal_library_compile_all: compiled 'reduce' library in 0.012 sec
ggml_metal_library_compile_all: compiled 'tri' library in 0.002 sec
ggml_metal_library_compile_all: compiled 'ssm' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'wkv' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'gated_delta_net' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'solve_tri' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'rope' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'conv' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'upscale' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'argsort' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'pool' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'misc' library in 0.003 sec
ggml_metal_library_compile_all: loaded 37 libraries from embedded data in 0.017 sec (max single = 0.016 sec)
ggml_metal_rsets_init: creating a residency set collection (keep_alive = 180 s)
ggml_metal_device_init: GPU name:   MTL0 (Apple M2)
ggml_metal_device_init: GPU family: MTLGPUFamilyApple8  (1008)
ggml_metal_device_init: GPU family: MTLGPUFamilyMetal4  (5002)
ggml_metal_device_init: simdgroup reduction   = true
ggml_metal_device_init: simdgroup matrix mul. = true
ggml_metal_device_init: has unified memory    = true
ggml_metal_device_init: has bfloat            = true
ggml_metal_device_init: has tensor            = false
ggml_metal_device_init: use residency sets    = true
ggml_metal_device_init: use shared buffers    = true
ggml_metal_device_init: recommendedMaxWorkingSetSize  = 15032.39 MB
| model                          |       size |     params | backend    | threads | n_ubatch | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | -------: | -----: | -----: | --: | --------------: | -------------------: |
| inkling2_loop ?B Q6_K          |   8.37 GiB |    26.07 B | MTL,BLAS   |       4 |      256 |   q8_0 |   q8_0 |   1 |            tg64 |         19.81 ± 0.01 |
| inkling2_loop ?B Q6_K          |   8.37 GiB |    26.07 B | MTL,BLAS   |       4 |      256 |   q8_0 |   q8_0 |   1 |   tg64 @ d16384 |         14.95 ± 0.20 |

build: 4a64087 (17)
