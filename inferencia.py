from struct import pack, unpack

def predict(d, row):
    x = [(row[k]-mu)/sd for k,mu,sd in zip(d['num'],d['means'],d['scales'])]
    x.extend(float(row[k]==v) for k,vals in d['cats'].items() for v in vals)
    fmt = '<%df' % len(x)
    x = unpack(fmt,pack(fmt,*x))
    total = [0.0]*3
    for tree in d['trees']:
        i = 0
        while tree[i][0]>=0:
            feature,cut,right = tree[i]
            i = i+1 if x[feature]<=cut else right
        for j,value in enumerate(tree[i][1:]):
            total[j] += value
    return [v/len(d['trees']) for v in total]

