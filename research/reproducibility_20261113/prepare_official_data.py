"""Prepare the exact annual-forcing and December-state inputs from official files."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np

AGES = [1,10,20,30,50,70,100,150,200,250,300,350,400,450,500]
SCENARIOS = ["ssp126","ssp585"]
BAD = list(range(8,32))+[135]

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def annual_forcing(source, destination, sites):
    """Match the original float32 month-axis mean in chunks of 400 sites."""
    raw=np.load(source,mmap_mode="r",allow_pickle=False)
    if raw.shape != (sites,40,12,136):
        raise ValueError(f"Unexpected monthly forcing shape: {source}: {raw.shape}")
    temporary=Path(str(destination)+".tmp")
    result=np.lib.format.open_memmap(temporary,mode="w+",dtype=np.float32,shape=(sites,40,136))
    for start in range(0,sites,400):
        stop=min(start+400,sites)
        result[start:stop]=np.asarray(raw[start:stop],dtype=np.float32).mean(axis=2)
    result.flush()
    del result
    temporary.replace(destination)

def test_inputs(source, output):
    """Read the two official NPZ archives without exposing arbitrary ZIP paths."""
    for scenario in SCENARIOS:
        archive=source/f"test_{scenario}.npz"
        with zipfile.ZipFile(archive) as zipped, tempfile.TemporaryDirectory(prefix="test_extract_",dir=output) as temporary:
            members={}
            for expected in ("test_x.npy","test_y0.npy"):
                matches=[name for name in zipped.namelist() if Path(name).name==expected]
                if len(matches)!=1:
                    raise ValueError(f"Expected one {expected} in {archive}, found {matches}")
                members[expected]=matches[0]
            for filename, member in members.items():
                destination=Path(temporary)/filename
                with zipped.open(member) as incoming,destination.open("wb") as outgoing:
                    shutil.copyfileobj(incoming,outgoing,1<<22)
            initial=np.load(Path(temporary)/"test_y0.npy",allow_pickle=False)
            if initial.shape!=(6171,15,7) or initial.dtype!=np.float32:
                raise ValueError(f"Unexpected initial-state contract for {scenario}")
            np.save(output/f"{scenario}_test_y0.npy",initial)
            annual_forcing(Path(temporary)/"test_x.npy",output/f"test_xann_{scenario}.npy",6171)
        print(f"Prepared {scenario}",flush=True)
    shutil.copy2(source/"sample_submission.csv",output/"sample_submission.csv")

def training_inputs(source, output):
    """Select year0 and all December states, preserving the audited age order."""
    target_path=output/"train_ydec.npy"
    target=np.lib.format.open_memmap(target_path,mode="w+",dtype=np.float32,shape=(54152,15,41,7))
    initial=np.empty((54152,15,7),np.float32)
    for age_index,age in enumerate(AGES):
        raw=np.load(source/f"glob_Y{age:03d}.npy",mmap_mode="r",allow_pickle=False)
        if raw.shape!=(54152,41,12,7):
            raise ValueError(f"Unexpected raw target shape for age {age}: {raw.shape}")
        for start in range(0,54152,3000):
            stop=min(start+3000,54152)
            december=np.asarray(raw[start:stop],dtype=np.float32)[:,:,11,:]
            target[start:stop,age_index]=december
            initial[start:stop,age_index]=december[:,0,:]
        print(f"Prepared December targets for age {age}",flush=True)
    target.flush()
    np.save(output/"train_y0.npy",initial)
    np.save(output/"train_y40.npy",np.asarray(target[:,:,40,:],np.float32))
    del target
    annual_forcing(source/"glob_X_fea.npy",output/"train_xann.npy",54152)
    shutil.copy2(source/"data_stats.npz",output/"data_stats.npz")
    (output/"bad_channels.json").write_text(json.dumps(BAD),encoding="utf-8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition",type=Path,required=True,help="Directory with test_ssp126.npz, test_ssp585.npz and sample_submission.csv.")
    parser.add_argument("--training-source",type=Path,help="Optional original CarbonGlobe directory, required only to repeat training.")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use an empty new output directory; existing derived arrays are not overwritten.")
    args.output.mkdir(parents=True,exist_ok=True)
    test_inputs(args.competition,args.output)
    if args.training_source:
        training_inputs(args.training_source,args.output)
    outputs={}
    for path in sorted(args.output.iterdir()):
        if path.is_file():
            outputs[path.name]={"bytes":path.stat().st_size,"sha256":digest(path)}
    report={"status":"complete","target_year":40,"target_month_index":11,"age_order":AGES,
            "forcing_reduction":"float32 arithmetic mean over month axis2",
            "training_arrays_created":args.training_source is not None,
            "numpy":np.__version__,"outputs":outputs}
    (args.output/"preprocessing_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
