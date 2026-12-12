"""Append the RESI block(s) of a custom topology to a copy of the stock CGenFF RTF.

`karml prepare-mm-dataset` reads one topology file (--rtf-path) and does not look at
KARML_CGENFF_EXTRA_RTF, so a custom residue has to be in that one file.

    python merge_rtf.py lsd.rtf lsd_merged.rtf
    python merge_rtf.py lsd.rtf lsd_merged.rtf --stock path/to/top_all36_cgenff.rtf

The custom residue must use atom types the stock file already declares (MASS records);
new atom types would also need NONBONDED lines in the file given as --prm-path.
"""
import argparse
from pathlib import Path


def stock_rtf() -> Path:
    from karml.data.cgenff_dataset import DEF_RTF_PATH

    return Path(DEF_RTF_PATH)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("custom_rtf", type=Path, help="topology with the new RESI block(s), e.g. lsd.rtf")
    p.add_argument("out", type=Path, help="merged topology to write")
    p.add_argument("--stock", type=Path, default=None, help="stock CGenFF RTF (default: the one bundled with karml)")
    args = p.parse_args()

    stock = (args.stock or stock_rtf()).read_text(encoding="utf-8", errors="replace").splitlines()
    while stock and stock[-1].strip().upper() in ("", "END"):
        stock.pop()
    custom = args.custom_rtf.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(custom) if line.startswith(("RESI", "PRES"))]
    if not starts:
        raise SystemExit(f"no RESI/PRES record in {args.custom_rtf}")
    block = custom[starts[0]:]
    while block and block[-1].strip().upper() in ("", "END"):
        block.pop()
    names = [custom[i].split()[1] for i in starts]
    taken = {line.split()[1] for line in stock if line.startswith(("RESI", "PRES")) and len(line.split()) > 1}
    clash = sorted(set(names) & taken)
    if clash:
        raise SystemExit(f"residue name(s) already in the stock topology: {', '.join(clash)}")
    args.out.write_text("\n".join(stock + ["", *block, "", "END", ""]), encoding="utf-8")
    print(f"wrote {args.out}: stock CGenFF + {', '.join(names)}")


if __name__ == "__main__":
    main()
