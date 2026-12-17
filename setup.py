# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
import os
import pathlib
import re
import shutil
import sys
from typing import ClassVar, NamedTuple

import setuptools
from setuptools.command.build_py import build_py
from wheel.bdist_wheel import bdist_wheel

build_architecture_path = pathlib.Path(__file__).parent / "warp" / "_src" / "build_architecture.py"
build_architecture_spec = importlib.util.spec_from_file_location("warp_build_architecture", build_architecture_path)
if build_architecture_spec is None or build_architecture_spec.loader is None:
    raise RuntimeError(f"Could not load build architecture helpers from {build_architecture_path}")
build_architecture_module = importlib.util.module_from_spec(build_architecture_spec)
build_architecture_spec.loader.exec_module(build_architecture_module)
machine_architecture = build_architecture_module.machine_architecture

# Parse --build-option arguments meant for the bdist_wheel command. We have to parse these
# ourselves because when bdist_wheel runs it's too late to select a subset of libraries for package_data.
parser = argparse.ArgumentParser()
parser.add_argument("command")
parser.add_argument(
    "--platform",
    "-P",
    type=str,
    default="",
    help="Wheel platform: windows-x86_64|windows-aarch64|linux-x86_64|linux-aarch64|macos-aarch64",
)
parser.add_argument(
    "--manylinux",
    "-M",
    type=str,
    default="manylinux_2_28",
    help="Manylinux flavor for Linux wheels: manylinux_2_28|manylinux_2_34",
)
args = parser.parse_known_args()[0]


def machine_os() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "linux":
        return "linux"
    if sys.platform == "darwin":
        return "macos"
    raise RuntimeError(f"Unrecognized system platform {sys.platform}")


class Platform(NamedTuple):
    os: str
    arch: str
    fancy_name: str
    extensions: tuple[str, ...]
    tag: str

    def name(self) -> str:
        return self.os + "-" + self.arch

    def get_platform_tag(self, manylinux_flavor: str | None = None) -> str:
        """Get the platform tag, with optional manylinux flavor override for Linux."""
        if self.os == "linux" and manylinux_flavor:
            return f"{manylinux_flavor}_{self.arch}"
        return self.tag


platforms = [
    Platform("windows", "x86_64", "Windows x86-64", (".dll", ".lib"), "win_amd64"),
    Platform("windows", "aarch64", "Windows ARM64", (".dll", ".lib"), "win_arm64"),
    Platform("linux", "x86_64", "Linux x86-64", (".so",), "manylinux_2_28_x86_64"),
    Platform("linux", "aarch64", "Linux AArch64", (".so",), "manylinux_2_34_aarch64"),
    Platform("macos", "aarch64", "macOS ARM64", (".dylib",), "macosx_11_0_arm64"),
]


class Library(NamedTuple):
    file: str
    directory: str
    platform: Platform


# Enumerate warp/bin libraries
def detect_warp_libraries():
    detected_libraries = set()
    warp_bin = pathlib.Path("warp/bin")
    for file in warp_bin.rglob("*.*"):
        for p in platforms:
            if os.path.splitext(file.name)[1] in p.extensions:
                # If this is a local build, assume we want a wheel for this machine's architecture
                if file.parent.name == "bin" and p.os == machine_os() and p.arch == machine_architecture():
                    detected_libraries.add(Library(file.name, "bin/", p))
                else:
                    # Expect libraries to be in a subdirectory named after the wheel platform
                    platform_name = p.name()
                    if file.parent.name == platform_name:
                        detected_libraries.add(Library(file.name, "bin/" + platform_name + "/", p))

    if len(detected_libraries) == 0:
        raise Exception("No libraries found in warp/bin. Please run build_lib.py first.")

    return detected_libraries


detected_libraries = detect_warp_libraries()
detected_platforms = {lib.platform for lib in detected_libraries}

wheel_platform = None  # The one platform for which we're building a wheel

if args.command == "bdist_wheel":
    if args.platform != "":
        for p in platforms:
            if args.platform == p.name():
                wheel_platform = p
                print(f"Platform argument specified for building {p.fancy_name} wheel")
                break

        if wheel_platform is None:
            print(f"Platform argument '{args.platform}' not recognized")
        elif wheel_platform not in detected_platforms:
            print(f"No libraries found for {wheel_platform.fancy_name}")
            print("Falling back to auto-detection")
            wheel_platform = None

    if wheel_platform is None:
        if len(detected_platforms) > 1:
            print("Libraries for multiple platforms were detected.")
            print("Run `python -m build --wheel -C--build-option=-P<platform>` to select a specific one.")
            print("Available platforms: windows-x86_64, windows-aarch64, linux-x86_64, linux-aarch64, macos-aarch64")
            # Select the libraries corresponding with the this machine's platform
            for p in platforms:
                if p.os == machine_os() and p.arch == machine_architecture():
                    wheel_platform = p
                    break

        if wheel_platform is None:
            # Just pick the first one
            wheel_platform = next(iter(detected_platforms))

    print("Creating Warp wheel for " + wheel_platform.fancy_name)


# Binary wheel distribution builds assume that the platform you're building on will be the platform
# of the package. This class overrides the platform tag.
# https://packaging.python.org/en/latest/specifications/platform-compatibility-tags
class WarpBDistWheel(bdist_wheel):
    # Even though we parse the platform argument ourselves, we need to declare it here as well so
    # setuptools.Command can validate the command line options.
    user_options: ClassVar[list[tuple[str, str, str]]] = [
        *bdist_wheel.user_options,
        ("platform=", "P", "Wheel platform: windows-x86_64|windows-aarch64|linux-x86_64|linux-aarch64|macos-aarch64"),
        ("manylinux=", "M", "Manylinux flavor for Linux wheels: manylinux_2_28|manylinux_2_34"),
    ]

    def initialize_options(self):
        super().initialize_options()
        self.platform = ""
        self.manylinux = ""

    def get_tag(self):
        if wheel_platform is not None:
            # The wheel's complete tag format is {python tag}-{abi tag}-{platform tag}.
            manylinux_flavor = args.manylinux if args.manylinux else None
            return "py3", "none", wheel_platform.get_platform_tag(manylinux_flavor)
        else:
            # The target platform was not overridden. Fall back to base class behavior.
            return bdist_wheel.get_tag(self)

    def run(self):
        super().run()

        # Clean up so we can re-invoke `py -m build --wheel -C--build-option=--platform=...`
        # See https://github.com/pypa/setuptools/issues/1871 for details.
        shutil.rmtree("./build", ignore_errors=True)
        shutil.rmtree("./warp_lang.egg-info", ignore_errors=True)


class WarpBuildPy(build_py):
    def run(self):
        super().run()
        # A ROCm marker's first line is the build machine's ROCm root, which only a source build without the ROCm
        # Python packages reads; a wheel depends on those packages, so its copy keeps only the version line
        for marker in pathlib.Path(self.build_lib, "warp", "bin").glob("*.rocm"):
            lines = marker.read_text().splitlines()
            marker.write_text("\n" + (lines[1] if len(lines) > 1 else "") + "\n", newline="\n")


# Distributions are identified as non-pure (i.e. containing non-Python code, or binaries) if the
# setuptools.setup() `ext_modules` parameter is not empty, but this assumes building extension
# modules from source through the Python build. This class provides an override for prebuilt binaries:
class BinaryDistribution(setuptools.Distribution):
    def has_ext_modules(self):
        return True

    def parse_config_files(self, *args, **kwargs):
        super().parse_config_files(*args, **kwargs)
        # pyproject.toml declares the dependencies every wheel has
        if extra_requirements:
            self.install_requires = [*self.install_requires, *extra_requirements]
            self.metadata.install_requires = self.install_requires
        if rocm_wheel and "+" not in self.metadata.version:
            # the version names the ROCm the wheel requires and the revision of the port (setuptools may parse the
            # configuration more than once)
            self.metadata.version = self.metadata.version.strip() + rocm_label
        if rocm_wheel:
            # PyPI has no ROCm classifier; a ROCm wheel only drops the CUDA ones
            self.metadata.classifiers = [
                c for c in self.metadata.classifiers if not c.startswith("Environment :: GPU :: NVIDIA CUDA")
            ]


WINDOWS_REQUIRED_LIBRARIES = {
    "warp.dll",
    "warp.lib",
    "warp-clang.dll",
    "warp-clang.lib",
}


def get_warp_libraries(platform):
    libraries = []
    for library in detected_libraries:
        if library.platform == platform:
            src = "warp/" + library.directory + library.file
            dst = "warp/bin/" + library.file
            if src != dst:
                shutil.copyfile(src, dst)

            libraries.append("bin/" + library.file)

            # A ROCm build leaves a marker next to the library that the loader checks
            if os.path.exists(src + ".rocm"):
                if src != dst:
                    shutil.copyfile(src + ".rocm", dst + ".rocm")
                libraries.append("bin/" + library.file + ".rocm")
            elif src != dst and os.path.exists(dst + ".rocm"):
                os.remove(dst + ".rocm")

    if platform.os == "windows":
        found = {pathlib.PurePosixPath(path).name for path in libraries}
        missing = sorted(WINDOWS_REQUIRED_LIBRARIES - found)
        if missing:
            raise RuntimeError(f"Missing required {platform.fancy_name} native libraries: {', '.join(missing)}")

    return libraries


# Returns the requirement on the ROCm Python packages for the ROCm minor version recorded in a ROCm build's marker
# (the ROCm root on the first line, its version on the second), and the local version label of the wheel, which names
# that ROCm and the revision of the AMD GPU port (e.g. 1.16.1+rocm10.2.amd0)
def get_rocm_requirement(marker):
    with open(marker) as f:
        lines = f.read().splitlines()
    match = re.match(r"(\d+)\.(\d+)", lines[1].strip() if len(lines) > 1 else "")
    if not match:
        raise Exception(f"{marker} does not record the ROCm version. Please run build_lib.py again.")
    major, minor = int(match[1]), int(match[2])
    version = pathlib.Path("VERSION.md").read_text().strip()
    if "+" in version:
        raise Exception(
            f"The version {version} in VERSION.md already has a local label; a ROCm wheel gets its label "
            "from the build. Remove the label from VERSION.md."
        )
    revision = re.search(r"^_amd_revision: int = (\d+)$", pathlib.Path("warp/config.py").read_text(), re.MULTILINE)
    if not revision:
        raise Exception("warp/config.py does not define _amd_revision.")
    return f"rocm>={major}.{minor},<{major}.{minor + 1}", f"+rocm{major}.{minor}.amd{revision[1]}"


license_files = ["LICENSE.md", "licenses/*.txt"]
extra_requirements = []
rocm_wheel = False
rocm_label = ""

if wheel_platform is not None:
    warp_binary_libraries = get_warp_libraries(wheel_platform)
    rocm_markers = [lib for lib in warp_binary_libraries if lib.endswith(".rocm")]
    rocm_wheel = bool(rocm_markers)
    if rocm_markers:
        # A ROCm wheel depends on the ROCm runtime packages and contains no NVIDIA software
        rocm_requirement, rocm_label = get_rocm_requirement("warp/" + rocm_markers[0])
        extra_requirements.append(rocm_requirement)
        nvidia_licenses = ("cuda-LICENSE.txt", "libmathdx-LICENSE.txt", "nvrtc-LICENSE.txt")
        license_files = ["LICENSE.md"] + [
            path.as_posix()
            for path in sorted(pathlib.Path("licenses").glob("*.txt"))
            if path.name not in nvidia_licenses
        ]
else:
    warp_binary_libraries = []  # Not needed during egg_info command

setuptools.setup(
    package_data={
        "": [
            "py.typed",
            "native/*.cpp",
            "native/*.cu",
            "native/*.h",
            "native/clang/*.cpp",
            "native/libdevice/*",
            "native/nanovdb/*.h",
            "tests/assets/*",
            "examples/assets/*",
            *warp_binary_libraries,
        ]
    },
    distclass=BinaryDistribution,
    cmdclass={"bdist_wheel": WarpBDistWheel, "build_py": WarpBuildPy},
    license_files=license_files,
)
