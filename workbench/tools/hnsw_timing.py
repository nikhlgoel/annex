import time, numpy as np, sys, tempfile
from annex import Database
rng=np.random.default_rng(0)
n=int(sys.argv[1]); d=64
X=rng.normal(size=(n,d)).astype('float32')
db=Database(tempfile.mkdtemp())
c=db.create_collection("c",dim=d,index="hnsw",metric="cosine") if False else None
from annex import kernel
import annex
print(annex.__file__)
c=db.create_collection("c",dim=d,metric="cosine",index="hnsw")
t=time.perf_counter()
for i in range(n): c.upsert(f"d{i}",X[i])
print("insert",n,round(time.perf_counter()-t,2))
t=time.perf_counter()
for i in range(200): c.search(X[i],k=10)
print("search x200",round(time.perf_counter()-t,3))
