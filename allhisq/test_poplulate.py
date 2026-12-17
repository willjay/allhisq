import os
def main():
    prefix = 'python poplulate_db.py a'
    path = '/home/wjay/dbs/allHISQ/'
    suffixes = [
        'a0.15/l3248f211b580m002426m06730m8447-allHISQ 1/27',
        'a0.12/l4864f211b600m001907m05252m6382-allHISQ 1/27',
        'a0.12/l3264f211b600m00507m0507m628-allHISQ 1/10',
        'a0.12/l2464f211b600m0102m0509m635-allHISQ-redo 1/5',
        'a0.088/l6496f211b630m0012m0363m432-allHISQ 1/27',
        'a0.088/l4896f211b630m00363m0363m430-allHISQ 1/10',
        'a0.057/l96192f211b672m0008m022m260-allHISQ 1/27',
        'a0.057/l64144f211b672m0024m024m286-allHISQ 1/10',
        'a0.057/l48144f211b672m0048m024m286-allHISQ-run1 1/5',
        'a0.042/l144288f211b700m000569m01555m1827-allHISQ-build 1/27',
        'a0.042/l64192f211b700m00316m0158m188-allHISQ-run1 1/5',
    ]
    for suffix in suffixes:
        cmd = f'{prefix} {path}{suffix}'
        print(cmd)
        # os.system(cmd)

if __name__ == '__main__':
    main()