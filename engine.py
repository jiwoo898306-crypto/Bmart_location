"""B마트 6개 구 PPC MCLP / p-median tie break / CFLP.
All original inputs are user-supplied CSVs. scipy HiGHS MILP optimizer.
Delivery costs are ALREADY deducted in margin_low/high: DO NOT subtract them again.
"""
from __future__ import annotations
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'


def read_csv(filename):
    with (DATA / filename).open('r', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def as_float(rows, key):
    return np.array([float(row[key]) for row in rows], dtype=float)


def matrix(filename, rowkey, expected_rows, expected_cols):
    rows = read_csv(filename)
    if [r[rowkey] for r in rows] != list(expected_rows):
        raise ValueError(f'{filename}: 수요지 ID 순서 불일치')
    return np.array([[float(r[c]) for c in expected_cols] for r in rows], dtype=float)


@dataclass
class Dataset:
    demand: list
    candidates: list
    existing: list
    oa: list
    params: dict
    dong_candidate: np.ndarray
    dong_existing: np.ndarray
    pw_candidate: np.ndarray
    pw_existing: np.ndarray
    oa_candidate: np.ndarray
    oa_existing: np.ndarray
    dong_pop: np.ndarray
    dong_orders: np.ndarray
    oa_pop: np.ndarray
    oa_orders: np.ndarray
    oa_dong_ix: np.ndarray


@lru_cache(maxsize=1)
def load():
    demand=read_csv('demand(1).csv')
    cand=read_csv('candidates.csv')
    existing=read_csv('existing_ppc(1).csv')
    oa=read_csv('oa_population.csv')
    params={r['param']:float(r['value']) for r in read_csv('params(1).csv')}
    d_ids=[r['dong_id'] for r in demand]
    c_ids=[r['cand_id'] for r in cand]
    p_ids=[r['ppc_id'] for r in existing]
    if len(set(d_ids)) != len(d_ids) or len(set(c_ids)) != len(c_ids):
        raise ValueError('중복 수요지 또는 후보지 ID')
    if set(d_ids) != set(c_ids):
        raise ValueError('수요지와 후보지 행정동 ID 불일치')
    oa_ids=[r['oa_cd'] for r in oa]
    d_index={v:i for i,v in enumerate(d_ids)}
    oa_dong_ix=np.array([d_index[x['dong_id']] for x in oa], dtype=int)
    oa_pop=np.array([float(x['share_in_dong'])*float(demand[d_index[x['dong_id']]]['population']) for x in oa])
    oa_orders=as_float(oa,'daily_orders')
    dong_pop=as_float(demand,'population')
    dong_orders=as_float(demand,'daily_orders')
    # Fail loudly if group totals do not reconcile; avoids double counting.
    if not np.allclose(np.bincount(oa_dong_ix,weights=oa_pop,minlength=len(demand)),dong_pop,rtol=0.0001,atol=1):
        raise ValueError('OA 인구 가중치 합계가 동 인구와 일치하지 않음')
    if not np.allclose(np.bincount(oa_dong_ix,weights=oa_orders,minlength=len(demand)),dong_orders,rtol=0.0001,atol=0.02):
        raise ValueError('OA 예상 주문량의 합이 동별 주문량과 일치하지 않음')
    return Dataset(demand,cand,existing,oa,params,
      matrix('dist_demand_candidate_km.csv','demand_id',d_ids,c_ids),
      matrix('dist_demand_ppc_km.csv','demand_id',d_ids,p_ids),
      matrix('dist_demand_candidate_km_pw.csv','demand_id',d_ids,c_ids),
      matrix('dist_demand_ppc_km_pw.csv','demand_id',d_ids,p_ids),
      matrix('dist_oa_candidate_km.csv','oa_cd',oa_ids,c_ids),
      matrix('dist_oa_ppc_km.csv','oa_cd',oa_ids,p_ids),
      dong_pop,dong_orders,oa_pop,oa_orders,oa_dong_ix)


def basis(data,detail):
    if detail == '집계구(OA)':
        return data.oa_pop,data.oa_orders,data.oa_candidate,data.oa_existing
    if detail == '인구가중 중심점':
        return data.dong_pop,data.dong_orders,data.pw_candidate,data.pw_existing
    return data.dong_pop,data.dong_orders,data.dong_candidate,data.dong_existing


def solve_mclp(radius=2., count=3, detail='집계구(OA)', ties_limit=10, seconds=35):
    ds=load()
    w,orders,dc,de=basis(ds,detail)
    existing_covered=(de<=radius+1e-10).any(axis=1)
    mask=~existing_covered
    weights=w[mask]
    coverage=dc[mask,:] <= radius+1e-10
    n=len(weights); k=len(ds.candidates)
    rr,cc=np.nonzero(coverage)
    # z_i <= sum_j cov_ij*x_j. Variables [x(0:k), z(k:k+n)].
    row=np.r_[rr,np.arange(n)]
    col=np.r_[cc,k+np.arange(n)]
    values=np.r_[-np.ones(len(rr)),np.ones(n)]
    A=coo_matrix((values,(row,col)),shape=(n,k+n)).tocsr()
    A=vstack([A,coo_matrix((np.ones(k),(np.zeros(k),np.arange(k))),shape=(1,k+n))],format='csr')
    ub=np.r_[np.zeros(n),count]
    lb=np.r_[np.full(n,-np.inf),count]
    c=np.r_[np.zeros(k),-weights]
    bounds=Bounds(np.zeros(k+n),np.ones(k+n))
    integrality=np.r_[np.ones(k,dtype=int),np.zeros(n,dtype=int)]
    solutions=[]; best=None; msg=''
    for nth in range(max(1,ties_limit)):
        res=milp(c=c,integrality=integrality,bounds=bounds,
                 constraints=LinearConstraint(A,lb,ub),
                 options={'time_limit':seconds,'mip_rel_gap':1e-9})
        if res.x is None: break
        chosen=tuple(int(v) for v in np.where(res.x[:k]>.5)[0]);
        if len(chosen)!=count: break
        covered=existing_covered|(dc[:,chosen]<=radius+1e-10).any(axis=1)
        covered_val=float(w[covered].sum())
        if best is None:best=covered_val
        if abs(best-covered_val)>max(0.001,1e-8*best):break
        dd=np.column_stack([de,dc[:,chosen]])
        best_dist=dd.min(axis=1)
        in_scope=best_dist<=radius+1e-10
        distance_weighted=float(np.dot(orders[in_scope],best_dist[in_scope]))
        solutions.append({'candidates':chosen,'covered':covered_val,
                          'increment':covered_val-float(w[existing_covered].sum()),
                          'population_rate':covered_val/float(w.sum()),
                          'distance_weighted':distance_weighted,
                          'mean_km':distance_weighted/max(float(orders[in_scope].sum()),1e-9),
                          'solver_status':res.status,'solver_message':res.message})
        # no-good cut excludes this exact combination without excluding other solutions.
        cut=coo_matrix((np.ones(count),(np.zeros(count),chosen)),shape=(1,k+n)).tocsr()
        A=vstack([A,cut],format='csr')
        lb=np.r_[lb,-np.inf];ub=np.r_[ub,count-1]
    return {'radius':radius,'count':count,'detail':detail,'baseline':float(w[existing_covered].sum()),
            'total':float(w.sum()),'best':best,'solutions':solutions,
            'tie_complete':len(solutions)<ties_limit,
            'warning':('MCLP가 제한 시간 내 최적해를 인증하지 못했을 수 있습니다' if solutions and solutions[0]['solver_status']!=0 else '')}


def _cflp_model(radius,count,margin,detail,blocked=(),seconds=50):
    ds=load(); _,demand,dc,de=basis(ds,detail)
    m=len(demand);n=len(ds.candidates);p=len(ds.existing)
    # Avoid explicitly introducing y variables for infeasible deliveries.
    distances=np.concatenate([de,dc],axis=1)
    rr,cc=np.where(distances<=radius+1e-10)
    arcs=len(rr)
    ystart=n
    # x candidate 0:n, y arc n:n+arcs
    # fixed cost is same at every candidate
    fixed=ds.params['fixed_cost_per_day']
    costs=np.r_[np.full(n,fixed),-demand[rr]*margin]
    # each demand unit can be assigned once: sum_j y_ij <=1
    row0=rr;col0=ystart+np.arange(arcs)
    # PPC facility capacity: sum_i demand_i*y <= cap_j*x_j for NEW sites
    row1=m+cc;col1=ystart+np.arange(arcs)
    # for new, - capacity*x <= 0; existing cap RHS
    cap_existing=as_float(ds.existing,'capacity_per_day')
    cap_new=ds.params['capacity_per_day']
    row_x=m+p+np.arange(n)
    col_x=np.arange(n)
    vals_x=-cap_new*np.ones(n)
    R=np.r_[row0,row1,row_x]
    C=np.r_[col0,col1,col_x]
    V=np.r_[np.ones(arcs),demand[rr],vals_x]
    A=coo_matrix((V,(R,C)),shape=(m+p+n,n+arcs)).tocsr()
    # for each facility j, facility row m+j, all facilities exist for capacity.
    lo=np.full(m+p+n,-np.inf)
    hi=np.r_[np.ones(m),cap_existing,np.zeros(n)]
    # x count == count
    A=vstack([A,coo_matrix((np.ones(n),(np.zeros(n),np.arange(n))),shape=(1,n+arcs))],format='csr')
    lo=np.r_[lo,count];hi=np.r_[hi,count]
    # exclude previous exact site combinations
    for ids in blocked:
        cut=coo_matrix((np.ones(len(ids)),(np.zeros(len(ids)),np.array(ids))),shape=(1,n+arcs)).tocsr()
        A=vstack([A,cut],format='csr');lo=np.r_[lo,-np.inf];hi=np.r_[hi,count-1]
    bounds=Bounds(np.zeros(n+arcs),np.ones(n+arcs))
    integrality=np.r_[np.ones(n,dtype=int),np.zeros(arcs,dtype=int)]
    res=milp(c=costs,integrality=integrality,bounds=bounds,
             constraints=LinearConstraint(A,lo,hi),options={'time_limit':seconds,'mip_rel_gap':1e-7})
    if res.x is None:return None
    chosen=tuple(np.flatnonzero(res.x[:n]>.5).tolist())
    allocations=res.x[ystart:]
    served_by_dong=np.bincount(rr,weights=demand[rr]*allocations,minlength=m)
    served_by_facility=np.bincount(cc,weights=demand[rr]*allocations,minlength=p+n)
    chosen_names=[ds.candidates[i]['dong'] for i in chosen]
    covered=(distances[:,list(range(p))+[p+i for i in chosen]]<=radius+1e-10).any(axis=1)
    # Return compact allocations only, to keep st.cache_data feasible.
    used=np.flatnonzero(allocations>1e-6)
    allocation_rows=[(int(rr[ix]),int(cc[ix]),float(demand[rr[ix]]*allocations[ix]),float(distances[rr[ix],cc[ix]])) for ix in used]
    operating=float(served_by_dong.sum()*margin-count*fixed)
    return {'candidates':chosen,'names':chosen_names,'operating':operating,
        'served':float(served_by_dong.sum()),'unserved':float(demand.sum()-served_by_dong.sum()),
        'orders_total':float(demand.sum()),'served_by_dong':served_by_dong.tolist(),
        'served_by_facility':served_by_facility.tolist(),
        'coverage_population':float(np.dot((ds.oa_pop if detail=='집계구(OA)' else ds.dong_pop),covered)),
        'coverage_rate':float(np.dot((ds.oa_pop if detail=='집계구(OA)' else ds.dong_pop),covered)/((ds.oa_pop if detail=='집계구(OA)' else ds.dong_pop).sum())),
        'allocations':allocation_rows,'status':res.status,'solver_message':res.message,
        'best_bound':float(res.mip_dual_bound) if res.mip_dual_bound is not None else None,
        'gap':float(res.mip_gap) if res.mip_gap is not None else None}


def solve_cflp(radius=2.,count=3,scenario='13%',detail='인구가중 중심점',top=5,seconds=50):
    ds=load()
    margin=ds.params['margin_high'] if scenario in ('낙관','13%','4,793.75원/건 · 객단가 대비 13%') else ds.params['margin_low']
    previous=[];result=[]
    # baseline: all 10 existing PPC with capacities, zero new sites, no fixed new cost
    baseline=_cflp_model(radius,0,margin,detail,(),seconds)
    baseline_profit=baseline['operating'] if baseline else None
    for i in range(top):
        sol=_cflp_model(radius,count,margin,detail,previous,seconds)
        if sol is None:break
        sol['increment']=sol['operating']-baseline_profit if baseline_profit is not None else None
        sol['rank']=i+1
        result.append(sol)
        previous.append(sol['candidates'])
    return {'results':result,'baseline':baseline,'baseline_profit':baseline_profit,
            'margin':margin,'radius':radius,'count':count,'detail':detail,'scenario':scenario}


def candidate_summary(radius,detail='집계구(OA)'):
    ds=load(); weights,orders,dc,de=basis(ds,detail)
    old=(de<=radius+1e-10).any(axis=1)
    rows=[]
    for k,c in enumerate(ds.candidates):
        cov=(dc[:,k]<=radius+1e-10)
        rows.append({'ID':c['cand_id'],'자치구':c['gu'],'행정동':c['dong'],
        '커버 수요지 수':len(set((ds.oa_dong_ix if detail=='집계구(OA)' else np.arange(len(ds.demand)))[cov])),
        '커버 인구':float(weights[cov].sum()),
        '신규 추가 인구':float(weights[cov&~old].sum()),
        '기존 중복 인구':float(weights[cov&old].sum()),
        '커버 예상 주문/일':float(orders[cov].sum())})
    return sorted(rows,key=lambda x:-x['신규 추가 인구'])


def check_inputs():
    ds=load()
    return {'행정동':len(ds.demand),'후보지':len(ds.candidates),'기존 PPC':len(ds.existing),
       '집계구':len(ds.oa),'총인구':float(ds.dong_pop.sum()),
       '총예상주문/일':float(ds.dong_orders.sum()),
       'OA 집계주문/일':float(ds.oa_orders.sum()),
       '집계구·동 주문오차':float(abs(ds.oa_orders.sum()-ds.dong_orders.sum()))}


if __name__=='__main__':
    import argparse,json
    cli=argparse.ArgumentParser(description='6구 PPC 최적화 검증')
    cli.add_argument('--model',choices=['check','mclp','cflp'],default='check')
    cli.add_argument('--radius',type=float,default=2.)
    cli.add_argument('--count',type=int,default=3)
    cli.add_argument('--detail',default=None)
    cli.add_argument('--scenario',default='낙관')
    args=cli.parse_args()
    if args.model=='check':output=check_inputs()
    elif args.model=='mclp':output=solve_mclp(args.radius,args.count,args.detail or '집계구(OA)',ties_limit=6)
    else:output=solve_cflp(args.radius,args.count,args.scenario,args.detail or '인구가중 중심점',top=5)
    if args.model=='cflp':
        output={k:v for k,v in output.items() if k not in ('results','baseline')}
        output['top']=[{k:v for k,v in row.items() if k not in ('allocations','served_by_dong','served_by_facility')} for row in solve_cflp(args.radius,args.count,args.scenario,args.detail or '인구가중 중심점',top=5)['results']]
    print(json.dumps(output,ensure_ascii=False,indent=2))
