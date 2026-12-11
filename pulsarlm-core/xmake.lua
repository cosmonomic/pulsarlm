set_project("pulsarlm-core")
set_xmakever("3.0.0")

add_rules("mode.release", "mode.debug")
set_defaultmode("debug")
set_policy("build.optimization.lto", true)
add_ldflags("-flto=auto")
add_shflags("-flto=auto")

option("torch_cmake_prefix", {default = "", description = "Torch's CMake prefix path, used to configure libtorch."})
option("tests", {default = true, description = "Build the Catch2 test binaries."})
option("cuda_arch", {default = "native", description = "Comma-separated GPU architectures the CUDA kernels are compiled for, such as sm_89,sm_120,compute_120."})
option("digest", {default = "sha256", values = {"sha256", "blake3"}, description = "Hash function behind page digests."})

option("nccl", {default = "", description = "NCCL's directory, holding include/nccl.h and lib/libnccl.so.2. Empty uses the compiler's default search paths."})

if is_config("digest", "blake3") then
    add_requires("blake3 1.8.7")
else
    add_requires("openssl3", {system = true})
end
local torch_envs = {CMAKE_PREFIX_PATH = get_config("torch_cmake_prefix")}
local cuda = get_config("cuda")
if cuda then
    -- Torch's FindCUDA reads CUDA_PATH and its enable_language(CUDA) reads CUDACXX; without them both search /usr/local/cuda.
    torch_envs.CUDA_PATH = cuda
    torch_envs.CUDACXX = path.join(cuda, "bin", "nvcc")
end
add_requires("cmake::Torch", {system = true, configs = {
    envs = torch_envs,
    presets = {CMAKE_LINK_DEPENDS_USE_LINKER = false},
}})

target("pulsarlm_ops")
    set_kind("static")
    set_languages("c++20")
    add_options("cuda_arch")
    on_load(function (target)
        target:add("cugencodes", table.unpack(get_config("cuda_arch"):split(",")))
    end)
    set_values("cuda.rdc", false)
    set_policy("build.cuda.devlink", false)
    add_cxflags("-fPIC")
    add_cuflags("-Xcompiler=-fPIC", "--expt-relaxed-constexpr", "--expt-extended-lambda")
    add_files("src/pulsarlm/ops/*.cpp", "src/pulsarlm/ops/cuda/*.cu", "src/pulsarlm/ops/cuda/attention/*.cu", "src/pulsarlm/ops/cuda/*.cpp")
    add_includedirs("inc", {public = true})
    add_includedirs("src")
    add_packages("cmake::Torch", {public = true})
target_end()

target("pulsarlm_core")
    set_kind("static")
    set_languages("c++23")
    add_deps("pulsarlm_ops")
    add_options("nccl", "cuda_arch")
    on_load(function (target)
        target:add("cugencodes", table.unpack(get_config("cuda_arch"):split(",")))
        local nccl = get_config("nccl")
        if nccl ~= "" then
            target:add("sysincludedirs", path.join(nccl, "include"), {public = true})
            target:add("linkdirs", path.join(nccl, "lib"), {public = true})
            target:add("rpathdirs", path.join(nccl, "lib"), {public = true})
        end
        target:add("links", ":libnccl.so.2", {public = true})
    end)
    set_values("cuda.rdc", false)
    set_policy("build.cuda.devlink", false)
    add_cxflags("-fPIC")
    add_cuflags("-Xcompiler=-fPIC", "--expt-relaxed-constexpr")
    add_files("src/pulsarlm/models/**.cpp")
    add_files("src/pulsarlm/*.cpp")
    add_files("src/pulsarlm/core/**.cpp")
    add_files("src/pulsarlm/core/**.cu")
    add_files("src/pulsarlm/digest/$(digest).cpp")
    add_includedirs("inc", {public = true})
    add_includedirs("src")
    add_headerfiles("inc/(**)")
    add_packages("cmake::Torch", {public = true})
    if is_config("digest", "blake3") then
        add_packages("blake3")
    else
        add_packages("openssl3")
    end
    add_defines("PULSARLM_DIGEST_FUNCTION=\"$(digest)\"", {public = true})
target_end()

if has_config("tests") then
    add_requires("catch2 3.5.4")

    for _, file in ipairs(os.files(path.join(os.scriptdir(), "tests/**/test_*.cpp"))) do
        target(path.basename(file))
            set_kind("binary")
            set_group("tests")
            set_languages("c++23")
            add_files(file)
            add_includedirs("src", "tests")
            add_deps("pulsarlm_core")
            add_packages("catch2")
            add_tests("default")
        target_end()
    end
end

target("bench_ops")
    set_kind("binary")
    set_group("benchmarks")
    set_default(false)
    set_languages("c++20")
    add_options("cuda_arch")
    on_load(function (target)
        target:add("cugencodes", table.unpack(get_config("cuda_arch"):split(",")))
    end)
    set_values("cuda.rdc", false)
    set_policy("build.cuda.devlink", false)
    add_cuflags("--expt-relaxed-constexpr")
    add_files("benchmarks/bench_ops.cu")
    add_deps("pulsarlm_core")
target_end()
