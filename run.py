import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--mode", type=str, required=True)

args = parser.parse_args()

if args.mode == "ml":
    import ml.train as train

elif args.mode == "dl":
    import dl.train as train

elif args.mode == "transformer":
    import tl.train as train