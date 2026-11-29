"""Create a new isolated workspace without modifying the archived result tables."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

REPO=Path(__file__).resolve().parents[1]
RUN_NAMES={'E05':'E05_Model_Comparison_20261128_020556','E06':'E06_Confidence_Calibration_20261128_025010','E07':'E07_Uncertainty_Analysis_20261128_025630','E08':'E08_Virtual_Observations_v1','E09':'E09_Active_Verification_v1'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--examples-only',action='store_true')
    args=parser.parse_args(); root=args.root.resolve()
    if root==REPO or REPO in root.parents or root in REPO.parents:
        parser.error('Choose a workspace outside the repository.')
    if root.exists() and any(root.iterdir()): parser.error('Workspace must be empty.')
    for d in ('02_processed_data','04_models','05_results/Figures','06_experiments'):(root/d).mkdir(parents=True,exist_ok=True)
    shutil.copy2(REPO/'data/waste_yolo_manifest.csv',root/'02_processed_data/waste_yolo_manifest.csv')
    if args.examples_only:
        archive=root/'02_processed_data/Waste_Dumpsites_YOLO_v1.zip'
        with ZipFile(archive,'w',compression=ZIP_DEFLATED) as z:
            for p in sorted((REPO/'data/example_subset').rglob('*')):
                if p.is_file(): z.write(p,'Waste_Dumpsites_v1/'+p.relative_to(REPO/'data/example_subset').as_posix())
        print('Created a four-image ZIP for notebook 06 only. Not suitable for training or E10.')
    else:
        for k,n in RUN_NAMES.items():shutil.copytree(REPO/'results'/k,root/'06_experiments'/n)
        shutil.copy2(REPO/'configs/E09_frozen_protocol.json',root/'06_experiments'/RUN_NAMES['E09']/'E09_frozen_protocol.json')
        print('Add complete original dataset ZIP and authorized model weights. E10 outputs are not copied, so replay can write into a new folder.')
    print(f'Set MASTER_THESIS_ROOT={root}')
if __name__=='__main__':main()
