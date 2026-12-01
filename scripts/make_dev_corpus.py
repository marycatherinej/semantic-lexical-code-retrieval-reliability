"""Convert recovered thesis data into an UNLABELLED retrieval development corpus."""
import argparse
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--input',default='data/recovered_java_methods.csv');p.add_argument('--output',default='data/java_corpus.csv');p.add_argument('--max-rows',type=int,default=1000)
a=p.parse_args();d=pd.read_csv(a.input)
d=d.dropna(subset=['text']).drop_duplicates(subset=['text']).head(a.max_rows).reset_index(drop=True)
d.insert(0,'doc_id',['java_%06d'%i for i in range(len(d))])
d[['doc_id','text','repo','file']].to_csv(a.output,index=False)
print('Saved',len(d),'unique Java methods to',a.output)
print('Defect labels intentionally excluded: they are NOT retrieval relevance judgments.')
