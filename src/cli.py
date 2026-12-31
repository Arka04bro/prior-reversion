import argparse
from .pipeline import Run


def main(index=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/smoke.yaml')
    parser.add_argument('--root')
    parser.add_argument('--allow-full',action='store_true')
    args=parser.parse_args()
    run=Run(args.config,args.root,args.allow_full)
    for i in (range(9) if index is None else [index]):
        print('Stage',i)
        out=run.stage(i)
        if i in (0,1,5,8):
            print(out)
    print(run.root)


if __name__=='__main__':
    main()
