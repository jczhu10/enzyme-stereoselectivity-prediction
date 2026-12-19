"""Reproduce arm 13 from cached ESM2 and geometry features."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parent
cfg=json.loads((root/'params.json').read_text())
cfg['simpleimputer']['missing_values']=np.nan
cols=['Y_A','Y_B','Y_C_plus_D']
f=np.load(root/'data/features.npz')
idx=pd.Index(f['names'])
assert idx.is_unique
def indices(df):
    ids=idx.get_indexer(df.Mutations)
    assert min(ids)>=0
    return ids

def fit(train):
    ids=indices(train)
    tr=make_pipeline(SimpleImputer(**cfg['simpleimputer']),
                     StandardScaler(**cfg['standardscaler']),PCA(**cfg['pca']))
    tr.fit(f['geometry'][ids])
    x=np.column_stack([f['esm'][ids],tr.transform(f['geometry'][ids])])
    return tr,RandomForestRegressor(**cfg['rf']).fit(x,train[cols].values)

def main():
    ref=root/'reference'
    table=pd.read_csv(ref/'13_ranks.csv')
    val=pd.read_csv(root/'data/validation43.csv',float_precision='round_trip')
    result=[]
    for n,product in [(71,'Y_A'),(110,'Y_B')]:
        train=pd.read_csv(root/f'data/training{n}.csv',float_precision='round_trip')
        assert len(train)==n
        tr,rf=fit(train)
        pred=rf.predict(np.column_stack([f['esm'],tr.transform(f['geometry'])]))
        if n==71:
            assert set(train.Mutations).isdisjoint(val.Mutations)
            mse=np.mean((pred[indices(val)]-val[cols].values)**2,axis=0)
            print('MSE',mse)
            expected=json.loads((ref/'13.json').read_text())['mse']
            np.testing.assert_allclose(mse,[expected[c] for c in cols],atol=1e-7)
        else:
            assert 'L175A/M245A' not in set(train.Mutations)
        rows=table[table.background.eq('L175A')==(n==110)].copy()
        y=pred[indices(rows)]
        np.testing.assert_allclose(y,rows[cols],atol=1e-7)
        rows[cols]=y
        rank=rows.groupby('background')[product].rank(method='min',ascending=False).astype(int)
        np.testing.assert_array_equal(rank,rows['rank'])
        rows['rank']=rank
        result.append(rows)
    allrows=pd.concat(result).sort_values(['background','rank'])
    allrows.to_csv(root/'generated_arm13.csv',index=False)
    print(allrows.set_index('Mutations').loc[['L175F/T223L/M245A','Y134I/L175F/M245T','L175F/T223L/M245T','L175A/M245A'],'rank'])

if __name__=='__main__':
    with threadpool_limits(4):
        main()
