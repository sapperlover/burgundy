from setuptools import Extension, setup


setup(
    ext_modules=[
        Extension(
            "burgundy._native",
            sources=[
                "src/burgundy/native/burgundy_core.cpp",
                "src/burgundy/native/burgundy_module.cpp",
            ],
            include_dirs=["src/burgundy/native"],
            extra_compile_args=["-std=c++17", "-O3", "-DNDEBUG"],
            language="c++",
        )
    ]
)
