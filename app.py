from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn & Retention Intelligence", page_icon="📉", layout="wide")
FEATURES = ["tenure_months","monthly_charge","support_tickets","autopay","usage_drop_pct","contract_month_to_month","contract_one_year","contract_two_year"]

@st.cache_data
def generate_dataset(n=4500, seed=42):
    rng=np.random.default_rng(seed)
    tenure=rng.integers(1,61,n); charge=np.round(rng.uniform(25,160,n),2)
    tickets=rng.poisson(1.4,n); contract=rng.choice(["Month-to-Month","One-Year","Two-Year"],n,p=[.55,.25,.20])
    autopay=rng.choice([0,1],n,p=[.35,.65]); drop=np.clip(rng.normal(12,18,n),-40,85)
    risk=np.select([contract=="Month-to-Month",contract=="One-Year"],[1.15,.2],default=-.5)
    z=-1.6+risk-.035*tenure+.014*charge+.32*tickets-.45*autopay+.025*drop
    p=1/(1+np.exp(-z)); y=rng.binomial(1,np.clip(p,.02,.92))
    return pd.DataFrame({"customer_id":[f"CUST_{10000+i}" for i in range(n)],"tenure_months":tenure,"monthly_charge":charge,"support_tickets":tickets,"contract_type":contract,"autopay":autopay,"usage_drop_pct":np.round(drop,1),"churned":y})

def features(df):
    x=np.column_stack([df["tenure_months"],df["monthly_charge"],df["support_tickets"],df["autopay"],df["usage_drop_pct"],(df["contract_type"]=="Month-to-Month").astype(int),(df["contract_type"]=="One-Year").astype(int),(df["contract_type"]=="Two-Year").astype(int)]).astype(float)
    return x

def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-30,30)))

@st.cache_resource
def train(seed=42):
    df=generate_dataset(seed=seed); x=features(df); y=df["churned"].to_numpy(float)
    rng=np.random.default_rng(seed); idx=rng.permutation(len(y)); cut=int(.8*len(y)); tr,te=idx[:cut],idx[cut:]
    mean=x[tr].mean(axis=0); scale=x[tr].std(axis=0); scale[scale==0]=1
    xs=(x-mean)/scale; xt=np.column_stack([np.ones(len(xs)),xs])
    w=np.zeros(xt.shape[1]); pos=max((y[tr]==0).sum(),1)/max((y[tr]==1).sum(),1)
    weights=np.where(y[tr]==1,min(pos,5),1)
    for _ in range(1400):
        p=sigmoid(xt[tr]@w); grad=xt[tr].T@((p-y[tr])*weights)/len(tr)+np.r_[0,np.full(len(w)-1,.002)]
        w-=.08*grad
    prob=sigmoid(xt[te]@w)
    return df,mean,scale,w,x[te],y[te],prob

def auc(y,p):
    order=np.argsort(p); ranks=np.empty(len(order)); ranks[order]=np.arange(1,len(order)+1)
    n1=y.sum(); n0=len(y)-n1
    return float((ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0)) if n1 and n0 else 0.5

df,mean,scale,w,x_test,y_test,probs=train()
st.title("Customer Churn & Retention Intelligence Engine")
st.caption("Churn prediction · logistic model · retention economics · interpretable feature drivers")
st.info("Portfolio demo using reproducible synthetic customer data. Scores and ROI are illustrative, not real customer outcomes.")
with st.sidebar:
    st.header("Decision controls")
    threshold=st.slider("Churn probability threshold",.10,.90,.45,.05)
    offer_cost=st.number_input("Retention offer cost ($ / customer)",1,500,25)
    save_rate=st.slider("Assumed save rate",.05,.80,.25,.05)
pred=(probs>=threshold).astype(int); tp=((pred==1)&(y_test==1)).sum(); fp=((pred==1)&(y_test==0)).sum(); fn=((pred==0)&(y_test==1)).sum()
precision=tp/max(tp+fp,1); recall=tp/max(tp+fn,1); f1=2*precision*recall/max(precision+recall,1e-9)
brier=float(np.mean((probs-y_test)**2))
a,b,c,d=st.columns(4); a.metric("ROC-AUC",f"{auc(y_test,probs):.3f}"); b.metric("Brier score",f"{brier:.3f}"); c.metric("F1 score",f"{f1:.3f}"); d.metric("Test customers",f"{len(y_test):,}")
tabs=st.tabs(["Retention economics","Churn drivers","Score a customer","Sample data"])
with tabs[0]:
    charges=x_test[:,1]; value=np.where(pred==1,charges*save_rate*6-offer_cost,0)
    p,q,r=st.columns(3); p.metric("Precision",f"{precision:.1%}"); q.metric("Recall",f"{recall:.1%}"); r.metric("Customers targeted",f"{pred.sum():,}")
    st.metric("Illustrative 6-month net retention value",f"${value.sum():,.0f}")
    st.caption("Illustration = monthly charge × assumed save rate × 6 − offer cost, for targeted customers. Not a causal estimate.")
    bins=np.linspace(0,1,11); hist=pd.DataFrame({"probability":pd.cut(probs,bins,include_lowest=True).astype(str),"actual churn":y_test}).groupby(["probability","actual churn"],observed=False).size().unstack(fill_value=0)
    st.subheader("Churn probability distribution"); st.bar_chart(hist)
    st.dataframe(pd.DataFrame({"actual_churn":y_test,"churn_probability":probs,"targeted":pred,"estimated_net_value":value}).head(25),use_container_width=True,hide_index=True)
with tabs[1]:
    names=["Tenure","Monthly charge","Support tickets","Autopay","Usage drop","Month-to-month","One-year","Two-year"]
    importance=pd.Series(np.abs(w[1:]),index=names).sort_values()
    st.subheader("Model coefficient magnitude (standardized features)")
    st.bar_chart(importance)
    st.caption("Coefficient magnitude indicates model influence direction-free; positive coefficients increase estimated churn odds, negative coefficients reduce them.")
    st.dataframe(pd.DataFrame({"feature":names,"coefficient":w[1:]}).sort_values("coefficient",ascending=False),hide_index=True,use_container_width=True)
with tabs[2]:
    c1,c2,c3=st.columns(3); tenure=c1.slider("Tenure (months)",1,60,8); charge=c2.slider("Monthly charge ($)",25.0,160.0,95.0); tickets=c3.slider("Support tickets",0,10,3)
    c4,c5,c6=st.columns(3); drop=c4.slider("Usage drop (%)",-40.0,85.0,35.0); contract=c5.selectbox("Contract",["Month-to-Month","One-Year","Two-Year"]); autopay=c6.selectbox("Autopay enabled",[1,0],format_func=lambda v:"Yes" if v else "No")
    one=pd.DataFrame([{"tenure_months":tenure,"monthly_charge":charge,"support_tickets":tickets,"contract_type":contract,"autopay":autopay,"usage_drop_pct":drop}])
    row=np.r_[1,(features(one)[0]-mean)/scale]; score=float(sigmoid(row@w))
    st.metric("Predicted churn probability",f"{score:.1%}"); st.progress(score)
    st.write("**Suggested action:** "+("Prioritize proactive retention outreach." if score>=threshold else "Monitor; no immediate offer under the current threshold."))
with tabs[3]:
    st.dataframe(df.head(100),use_container_width=True,hide_index=True)
    st.download_button("Download synthetic customer data",df.to_csv(index=False).encode(),"synthetic_customer_churn.csv","text/csv")
