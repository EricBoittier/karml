# Register the LSD residue for the karml commands that read KARML_CGENFF_EXTRA_*.
# Source it from this directory:  cd examples/lsd_dimer && . ./env.sh
# With `karml make-res --smiles ... --name LSD --out lsd` use lsd/lsd.rtf and lsd/lsd.prm instead.
# A path that does not exist is dropped without a message, so check with:
#   python -c "from karml.interfaces.pycharmmInterface.cgenff_residues import extra_cgenff_rtf_paths as f; print(f())"
export KARML_CGENFF_EXTRA_RTF="$PWD/lsd_append.rtf"
export KARML_CGENFF_EXTRA_PRM="$PWD/lsd_append.prm"
