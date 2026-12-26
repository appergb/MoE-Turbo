"""Build the Windows state capture variant."""

from verification.native_variant import build_variant


def build() -> None:
    build_variant("probe", "state-probe.patch")


if __name__ == "__main__":
    build()
