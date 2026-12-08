"""Compare a generated final CSV with a separate historical reference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--tolerance",type=float,default=1e-6)
    args=parser.parse_args()
    actual=pd.read_csv(args.generated)
    reference=pd.read_csv(args.reference)
    for name,frame in (("generated",actual),("reference",reference)):
        if list(frame.columns)!=["id","height","agb"] or len(frame)!=185130 or not frame.id.is_unique:
            raise ValueError(f"Invalid submission structure: {name}")
        if not np.isfinite(frame[["height","agb"]].to_numpy()).all():
            raise ValueError(f"Nonfinite submission values: {name}")
    if set(actual.id)!=set(reference.id):
        raise ValueError("Submission ID sets differ.")
    a=actual.set_index("id").loc[reference.id,["height","agb"]].to_numpy()
    b=reference[["height","agb"]].to_numpy()
    difference=a-b
    maximum=float(np.abs(difference).max())
    fingerprint=digest(args.generated)
    historical=digest(args.reference)
    per_target={}
    for index,target in enumerate(("height","agb")):
        delta=difference[:,index]
        per_target[target]={"maximum_absolute_difference":float(np.abs(delta).max()),
                            "root_mean_squared_difference":float(np.sqrt(np.mean(delta*delta))),
                            "mean_difference":float(delta.mean())}
    report={"scope":"Final normalized submission comparison; differences are not predictive MSE against truth.",
            "generated_sha256":fingerprint,"reference_sha256":historical,
            "byte_identical":fingerprint==historical,"numeric_array_identical":bool(np.array_equal(a,b)),
            "same_row_order":bool(actual.id.equals(reference.id)),
            "maximum_absolute_difference":maximum,
            "maximum_relative_difference":float(np.max(np.abs(difference)/np.maximum(np.abs(b),1e-12))),
            "mean_squared_difference":float(np.mean(difference*difference)),
            "tolerance":args.tolerance,"matches_tolerance":maximum<=args.tolerance,
            "classification":"historical_numerical_reproduction" if maximum<=args.tolerance else "new_restored_candidate",
            "per_target":per_target,"rows":len(actual)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
