#!/usr/bin/env python3
"""bldd - reverse ldd for finding ELF executables using specified shared libraries."""

import argparse
import os
import stat
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

try:
    from elftools.common.exceptions import ELFError
    from elftools.elf.elffile import ELFFile
except ImportError:
    print(
        "Error: pyelftools is not installed. Install it via: pip install pyelftools",
        file=sys.stderr,
    )
    sys.exit(1)

ARCH_MAP: Dict[str, str] = {
    "EM_386": "x86",
    "EM_X86_64": "x86_64",
    "EM_ARM": "armv7",
    "EM_AARCH64": "aarch64",
}

ARCH_ALIASES: Dict[str, str] = {
    "x86": "x86",
    "i386": "x86",
    "i686": "x86",
    "x86_64": "x86_64",
    "x86-64": "x86_64",
    "amd64": "x86_64",
    "armv7": "armv7",
    "armv7l": "armv7",
    "arm": "armv7",
    "aarch64": "aarch64",
    "arm64": "aarch64",
}

ARCH_DISPLAY: Dict[str, str] = {
    "x86": "i386 (x86)",
    "x86_64": "x86-64",
    "armv7": "armv7",
    "aarch64": "aarch64",
}

ARCH_ORDER: List[str] = ["x86", "x86_64", "armv7", "aarch64"]


def _is_executable_file(file_path: Path) -> Tuple[bool, Optional[Path]]:
    """Check whether file_path resolves to a regular executable file."""
    try:
        resolved = file_path.resolve(strict=True)
    except OSError:
        return False, None

    if not resolved.is_file():
        return False, None

    if os.name == "posix":
        mode = resolved.stat().st_mode
        if not (mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)):
            return False, None
    elif not os.access(resolved, os.X_OK):
        return False, None

    return True, resolved


def analyze_elf_executable(file_path: Path) -> Tuple[Optional[str], Set[str]]:
    """Return (architecture, set_of_dt_needed_libs) for an executable ELF file."""
    is_exec, target_path = _is_executable_file(file_path)
    if not is_exec or target_path is None:
        return None, set()

    has_interp = False
    needed_libs: Set[str] = set()
    try:
        with target_path.open("rb") as f:
            elffile = ELFFile(f)
            header = elffile.header

            e_type = header["e_type"]
            e_entry = header["e_entry"]
            if e_type not in ("ET_EXEC", "ET_DYN"):
                return None, set()
            if e_type == "ET_DYN" and e_entry == 0:
                return None, set()

            raw_machine = header["e_machine"]
            arch = ARCH_MAP.get(raw_machine)
            if arch is None:
                return None, set()

            for segment in elffile.iter_segments():
                p_type = segment.header.p_type
                if p_type == "PT_INTERP":
                    has_interp = True
                elif p_type == "PT_DYNAMIC":
                    for tag in segment.iter_tags():
                        if tag.entry.d_tag == "DT_NEEDED":
                            lib_name = tag.needed
                            if not isinstance(lib_name, str):
                                lib_name = lib_name.decode("utf-8", errors="replace")
                            if lib_name:
                                needed_libs.add(lib_name)

            if e_type == "ET_DYN" and not has_interp:
                return None, set()

    except (ELFError, OSError, KeyError, AttributeError, ValueError):
        return None, set()

    if not needed_libs:
        return None, set()

    return arch, needed_libs


def scan_directory(
    search_dir: Path,
    target_libs: Optional[Set[str]] = None,
    allowed_archs: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, List[str]]]:
    """Recursively scan directory and build arch -> lib -> executable paths map."""
    arch_to_libs: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

    for dirpath, _, filenames in os.walk(search_dir, followlinks=False):
        for fname in filenames:
            candidate = Path(dirpath) / fname
            arch, libs = analyze_elf_executable(candidate)
            if arch is None or not libs:
                continue

            if allowed_archs and arch not in allowed_archs:
                continue

            for lib in libs:
                if target_libs and lib not in target_libs:
                    continue
                arch_to_libs[arch][lib].append(str(candidate))

    return arch_to_libs


def format_report(search_dir: Path, data: Dict[str, Dict[str, List[str]]]) -> str:
    """Format report sorted by executable count descending."""
    lines: List[str] = [
        f"Report on dynamic used libraries by ELF executables on {search_dir}",
        "",
    ]

    ordered_archs = ARCH_ORDER + [a for a in sorted(data.keys()) if a not in ARCH_ORDER]

    for arch in ordered_archs:
        libs_map = data.get(arch)
        if not libs_map:
            continue

        label = ARCH_DISPLAY.get(arch, arch)
        lines.append(f"----------- {label} -----------")

        deduped_libs: List[Tuple[str, List[str]]] = []
        for lib_name, paths in libs_map.items():
            unique_paths = sorted(set(paths))
            if unique_paths:
                deduped_libs.append((lib_name, unique_paths))

        sorted_libs = sorted(
            deduped_libs,
            key=lambda item: (-len(item[1]), item[0]),
        )

        for lib_name, unique_paths in sorted_libs:
            lines.append(f"{lib_name} ({len(unique_paths)} execs)")
            for exe_path in unique_paths:
                lines.append(f"    -> {exe_path}")

        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_architectures(raw_values: Optional[List[str]]) -> Set[str]:
    """Normalize architecture names/aliases into canonical architecture identifiers."""
    if not raw_values:
        return set(ARCH_ORDER)

    result: Set[str] = set()
    for item in raw_values:
        for part in item.split(","):
            key = part.strip().lower()
            if not key:
                continue
            canonical = ARCH_ALIASES.get(key)
            if canonical is None:
                supported = ", ".join(ARCH_ORDER)
                raise ValueError(
                    f"Unsupported architecture '{part}'. Supported values: {supported}"
                )
            result.add(canonical)

    return result if result else set(ARCH_ORDER)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bldd",
        description=(
            "Reverse ldd: list ELF executables using specified shared libraries, "
            "grouped by architecture and sorted by usage count."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  bldd libc.so.6 libssl.so.3
  bldd -d /usr/bin libc.so.6 libpthread.so.0 -o report.txt
  bldd --dir /opt/sysroot --arch x86_64,aarch64 -l libm.so.6
  bldd -d /bin --arch x86 armv7 --quiet -o report.txt
""",
    )
    parser.add_argument(
        "positional_libs",
        nargs="*",
        metavar="LIB",
        help="Target shared library names (e.g. libc.so.6). If omitted, lists all found libraries.",
    )
    parser.add_argument(
        "-l",
        "--libs",
        nargs="+",
        metavar="LIB",
        help="Target shared library names.",
    )
    parser.add_argument(
        "-d",
        "--dir",
        default="/usr/bin",
        metavar="DIR",
        help="Directory to scan recursively (default: /usr/bin).",
    )
    parser.add_argument(
        "-a",
        "--arch",
        nargs="+",
        metavar="ARCH",
        help="Target architectures (x86, x86_64, armv7, aarch64), space or comma separated (default: all).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="bldd_report.txt",
        metavar="FILE",
        help="Output report file path (default: bldd_report.txt).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress stdout report output and write only to file.",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    scan_dir = Path(args.dir)
    if not scan_dir.exists() or not scan_dir.is_dir():
        print(f"Error: directory does not exist: {scan_dir}", file=sys.stderr)
        return 1

    try:
        allowed_archs = parse_architectures(args.arch)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    combined_libs: List[str] = []
    if args.positional_libs:
        combined_libs.extend(args.positional_libs)
    if args.libs:
        combined_libs.extend(args.libs)
    target_libs: Optional[Set[str]] = set(combined_libs) if combined_libs else None

    data = scan_directory(scan_dir, target_libs=target_libs, allowed_archs=allowed_archs)
    report = format_report(scan_dir, data)

    if not args.quiet:
        print(report, end="")

    output_path = Path(args.output)
    try:
        if output_path.parent and str(output_path.parent) != ".":
            output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
    except OSError as exc:
        print(f"Error: failed to write report to '{output_path}': {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())