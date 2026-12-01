"""Agreement-aware code retrieval pilot. Requires independently labelled qrels for research claims."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr


def read_inputs(corpus_path, queries_path, qrels_path):
    c=pd.read_csv(corpus_path).fillna(''); q=pd.read_csv(queries_path).fillna(''); r=pd.read_csv(qrels_path).fillna('')
    for frame, cols in [(c,['doc_id','text']),(q,['query_id','query']),(r,['query_id','doc_id','relevance'])]:
        missing=set(cols)-set(frame.columns)
        if missing: raise ValueError(f'Missing columns: {missing}')
    c['doc_id']=c.doc_id.astype(str);q['query_id']=q.query_id.astype(str)
    r['query_id']=r.query_id.astype(str);r['doc_id']=r.doc_id.astype(str)
    if c.doc_id.duplicated().any() or q.query_id.duplicated().any(): raise ValueError('Duplicate IDs')
    if not set(r.doc_id).issubset(set(c.doc_id)): raise ValueError('Qrels contain missing doc IDs')
    if not set(r.query_id).issubset(set(q.query_id)): raise ValueError('Qrels contain missing query IDs')
    return c,q,r


def lexical_scores(c,q):
    v=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',ngram_range=(1,2),max_features=20000,sublinear_tf=True)
    docs=v.fit_transform(c.text.astype(str));queries=v.transform(q['query'].astype(str))
    return (queries @ docs.T).toarray()


def semantic_scores(c,q,model_name,batch_size=16):
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok=AutoTokenizer.from_pretrained(model_name)
    model=AutoModel.from_pretrained(model_name).eval()
    device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device)
    def encode(texts):
        out=[]
        for i in range(0,len(texts),batch_size):
            enc=tok(texts[i:i+batch_size],return_tensors='pt',truncation=True,padding=True,max_length=256)
            enc={k:v.to(device) for k,v in enc.items()}
            with torch.no_grad():
                h=model(**enc).last_hidden_state
                mask=enc['attention_mask'].unsqueeze(-1)
                pooled=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
                pooled=torch.nn.functional.normalize(pooled,p=2,dim=1)
            out.append(pooled.cpu().numpy())
        return np.concatenate(out,axis=0)
    de=encode(c.text.astype(str).tolist());qe=encode(q['query'].astype(str).tolist())
    return qe@de.T


def rrf(s,l,k=60):
    sr=np.argsort(np.argsort(-s,axis=1),axis=1)+1
    lr=np.argsort(np.argsort(-l,axis=1),axis=1)+1
    return 1/(k+sr)+1/(k+lr)


def evaluate(c,q,r,lex,sem,topk,threshold):
    hybrid=rrf(sem,lex)
    relevant={str(k):set(g.loc[pd.to_numeric(g.relevance)>0,'doc_id']) for k,g in r.groupby('query_id')}
    rows=[]; ranking=[]
    for i,query in q.iterrows():
        qid=str(query.query_id);truth=relevant.get(qid,set())
        if not truth: continue
        sl=np.argsort(-sem[i]);ll=np.argsort(-lex[i]);hl=np.argsort(-hybrid[i]);
        a=len(set(sl[:topk])&set(ll[:topk]))/min(topk,len(c))
        def hit(order):return int(any(str(c.iloc[j].doc_id) in truth for j in order[:topk]))
        semhit=hit(sl);lexhit=hit(ll);hybrid_hit=hit(hl)
        margin=float(sem[i,sl[0]]-sem[i,sl[1]]) if len(sl)>1 else 0
        action='VERIFY' if a<threshold else 'ACCEPT'
        # VERIFY is only a flag; no claimed downstream improvement without a verifier.
        rows.append(dict(query_id=qid,agreement_at_k=a,semantic_margin=margin,
                         semantic_hit_at_k=semhit,lexical_hit_at_k=lexhit,hybrid_hit_at_k=hybrid_hit,
                         semantic_error=1-semhit,decision=action))
        for name,order,scores in [('semantic',sl,sem[i]),('lexical',ll,lex[i]),('hybrid_rrf',hl,hybrid[i])]:
            for rank,j in enumerate(order[:topk],1):
                ranking.append(dict(query_id=qid,system=name,rank=rank,doc_id=str(c.iloc[j].doc_id),score=float(scores[j]),is_relevant=int(str(c.iloc[j].doc_id) in truth)))
    df=pd.DataFrame(rows); rankings=pd.DataFrame(ranking)
    if df.empty:raise ValueError('No queries with positive relevance judgments')
    summary={'queries_evaluated':len(df),'k':topk,'semantic_hit_rate':float(df.semantic_hit_at_k.mean()),
             'lexical_hit_rate':float(df.lexical_hit_at_k.mean()),'hybrid_hit_rate':float(df.hybrid_hit_at_k.mean()),
             'mean_agreement':float(df.agreement_at_k.mean()),'verify_fraction':float((df.decision=='VERIFY').mean())}
    if df.semantic_error.nunique()==2:
        summary['agreement_error_auroc']=float(roc_auc_score(df.semantic_error,1-df.agreement_at_k))
        summary['margin_error_auroc']=float(roc_auc_score(df.semantic_error,-df.semantic_margin))
    else:summary['auroc_note']='Undefined: only one error class in evaluated queries'
    return df,rankings,summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--corpus',required=True);ap.add_argument('--queries',required=True);ap.add_argument('--qrels',required=True)
    ap.add_argument('--out',default='results');ap.add_argument('--k',type=int,default=3)
    ap.add_argument('--threshold',type=float,default=0.34)
    ap.add_argument('--semantic-model',default='microsoft/codebert-base')
    ap.add_argument('--demo-semantic',action='store_true',help='Use word TF-IDF as a placeholder; NOT CodeBERT evidence')
    args=ap.parse_args()
    c,q,r=read_inputs(args.corpus,args.queries,args.qrels)
    lex=lexical_scores(c,q)
    if args.demo_semantic:
        v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=20000)
        sem=cosine_similarity(v.fit_transform(q['query'].astype(str).tolist()+c.text.astype(str).tolist())[:len(q)],
                              v.transform(c.text.astype(str)))
        method='char_tfidf_placeholder'
    else:
        sem=semantic_scores(c,q,args.semantic_model);method=args.semantic_model
    df,ranks,summary=evaluate(c,q,r,lex,sem,args.k,args.threshold)
    summary['semantic_method']=method;summary['evaluation_caveat']='Requires exhaustive candidate relevance judgments for reliable hit-rate/error interpretation; unjudged candidates are not necessarily irrelevant.'
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'query_metrics.csv',index=False);ranks.to_csv(out/'rankings.csv',index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
