from shared_sens import *
import numpy as np,pandas as pd
from collections import OrderedDict
def load(name):
    return pd.read_csv(R/(name+'.csv'))
pars=[
('H1','直接支持／共同邻接','0.65/0.35','0.55/0.45','0.75/0.25','第一阶段 HCAF','优先采用其他组学中直接相连的证据。','m1_hcaf/step2_multimodal_fusion.py'),
('H2','支持层数加成','0.30','0.20','0.40','第一阶段 HCAF','按层数的对数加权，逐层递减新增贡献。','m1_hcaf/step2_multimodal_fusion.py'),
('H3','边权平方项系数','0.85','0.65','1.05','第一阶段 HCAF','增大单层强连接与弱连接的区分度。','m1_hcaf/step2_multimodal_fusion.py'),
('G1','传播阻尼系数','0.55','0.45','0.65','第二阶段 LD-TCR','每步保留初始信号，限制远距离扩散。','m2_ld_tcr/m2_ld_tcr.py'),
('G2','分组的 r² 下限','0.50','0.40','0.60','第二阶段 LD-TCR','用代表标记的相关程度识别连锁信号。','m2_ld_tcr/loci.py'),
('G3','分组半径（Mb）','1.5','1.0','2.0','第二阶段 LD-TCR','仅归并同一染色体上的邻近信号。','m2_ld_tcr/loci.py'),
('M1','平滑常数 k₀','20','10','30','第二阶段 LD-TCR-Set','第20名的得分为0.5，缓和头部名次差异。','m2_ld_tcr/m2_ld_tcr.py'),
('M2','单个达标组乘数','0.50','0.25','0.75','第二阶段 LD-TCR-Set','仅1个LD组达标时降低该档富集得分。','m2_ld_tcr/m2_ld_tcr.py'),
('M3','最严阈值的权重','0.50','0.25','0.75','第二阶段 LD-TCR-Set','减弱最严阈值下少数强信号的影响。','m2_ld_tcr/m2_ld_tcr.py'),
('S1','直接／两步连接','0.70/0.30','0.60/0.40','0.80/0.20','第三阶段 SymG×E','以直接连接为主，兼顾共同邻接信息。','m3_sym_gxe/inputs.py'),
('S2','候选基因数','25','20','30','第三阶段 SymG×E','限定参与组合搜索的基因数。','m3_sym_gxe/shortlist.py'),
('S3','网络候选优先名额','8','6','10','第三阶段 SymG×E','优先取约三分之一，其余由分散信号补入。','m3_sym_gxe/shortlist.py'),
('S4','候选LD组数下限','20','16','24','第三阶段 SymG×E','25个候选最多占用5个组内追加名额。','m2_ld_tcr/loci.py'),
('S5','线性项上限','12','10','14','第三阶段 SymG×E','优先拟合主效应，限制线性项数。','m3_sym_gxe/fit.py'),
('S6','非线性项上限','8','6','10','第三阶段 SymG×E','限制新增组合项数，控制方程长度。','m3_sym_gxe/fit.py')]
cols=['编号','参数','原设定','较低水平','较高水平','所属阶段','设定依据及作用','对应脚本']
param=pd.DataFrame(pars,columns=cols)
levels={'base':'原设定'}
for cfg,a in zip(design,pars):
    assert cfg['tag']==a[0]
    for j,z in enumerate(['base','lower','upper']):
        assert float(cfg[z])==float(a[j+2].split('/')[0])
    for i,l in enumerate(['lo','hi']):
        levels[a[0]+'_'+l]=a[0]+'  '+a[3+i]
contexts={'all':'全局','seed':'种子','flower':'花','shoot':'茎尖'}
traits={'OIL':'含油量','PROTEIN':'蛋白质含量','OLEIC':'油酸含量','SEEDWEIGHT':'百粒重','MATDATE':'成熟期','YIELD':'产量','HEIGHT':'株高','FLOWERDATE':'开花期'}
prots={'G':'GRIN 材料','S1_RIL':'SoyNAM 品系','S2_Family':'SoyNAM 家系','S3_UnseenYear':'SoyNAM 跨年','full':'全群体'}
pairs=[('GmST05','OIL','TAG','CGT','TAG'),('GmSWEET39','OIL','H1_CCdel','H2～H4','H1'),('GmSWEET39','PROTEIN','H1_CCdel','H2～H4','H1'),('POWR1','OIL','+TE','无插入','有插入'),('POWR1','PROTEIN','+TE','无插入','有插入'),*[('Dt1','HEIGHT',x,'参考型',x) for x in ['R166W','R130K','P113L','R62S']],('E1','MATDATE','E1','e1-as','E1'),('E2','MATDATE','E2','e2','E2'),('E3','MATDATE','E3','e3-tr','E3'),('E1/E2/E3','FLOWERDATE','E1 E2 E3','000','111'),('E1/E2/E3','MATDATE','E1 E2 E3','000','111')]
def directions():
    data=load('S_directions')
    rows=[]
    for gene,tr,end,a,b in pairs:
        d=data[(data.gene==gene)&(data.trait==tr)&(data.end==end)].set_index('setting')
        cen=d.loc['base']; t=d.drop('base')
        assert len(t)==12
        rows.append([gene,traits[tr],a,b,int(cen.n_start),int(cen.n_end),cen.observed,cen.oof,t.oof.min(),t.oof.max(),int(t.concordant.sum())])
    return pd.DataFrame(rows,columns=['基因','性状','A组','B组','A组材料数','B组材料数','实测差','原预测差','扰动最小值','扰动最大值','扰动同向次数（共12次）'])
def main_metrics():
    records=[]
    def rows(label,df,metric):
        s=df.set_index('setting')[metric]
        b=s.at['base']; x=s.drop('base')
        records.append([label,len(x),b,x.min(),x.max(),(x-b).abs().max(),int((x>b+1e-10).sum()),int((abs(x-b)<=1e-10).sum()),int((x<b-1e-10).sum())])
    h=load('H_summary')
    for col,name in zip(['auc_all','auc_seed','seed_r','seed_adjusted','seed_cosine','atlas_r'],['全局网络通路 AUC','种子网络通路 AUC','种子近邻表达相关','种子近邻条件内相关','种子近邻代谢谱余弦','14组织近邻表达相关']):rows(name,h,col)
    for p in ['G','M']:
        q=load(p+'_summary')
        for pop,t in q.groupby('population'):
            rows(pop+(' 基因 MRR' if p=='G' else ' 模块 AUC'),t,'mrr' if p=='G' else 'auroc')
            rows(pop+(' 基因前20名命中数' if p=='G' else ' 模块前20名命中数'),t,'hits20')
        rows(('基因' if p=='G' else '模块')+'前20名命中数合计',q.groupby('setting',as_index=False).hits20.sum(),'hits20')
    s=load('S_summary')
    for c in list(prots)[:4]:rows(prots[c]+' 平均相关系数',s,c)
    for c,n in [('n_concordant','与实测同向的对比数'),('GmST05_delta','GmST05 联合替换差（百分点）'),('mean_gene_J','入式基因 Jaccard 系数'),('mean_nonlinear_J','非线性项 Jaccard 系数')]:rows(n,s,c)
    return pd.DataFrame(records,columns=['指标','扰动数','原设定','扰动最小值','扰动最大值','最大绝对变化','高于原值','等于原值','低于原值'])
if __name__=='__main__':
    param.to_csv(L/'取值依据.csv',index=False,encoding='utf-8-sig')
    directions().to_csv(R/'direction_ranges.csv',index=False,encoding='utf-8-sig')
    main_metrics().to_csv(R/'metric_ranges.csv',index=False,encoding='utf-8-sig')
