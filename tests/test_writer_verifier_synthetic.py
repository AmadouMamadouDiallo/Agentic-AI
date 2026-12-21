import sys, types, pathlib, importlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Bouchon pour la dépendance RAG optionnelle : les tests ciblent le rapport déterministe et le Verifier.
rag=types.ModuleType('src.rag.retriever'); rag.retrieve_style_profiles=lambda *a,**k: []
sys.modules['src.rag.retriever']=rag
from src.agents.writer import build_claims, build_deterministic_sections
from src.agents.verifier import verifier

patient={'PatientID':1,'Sex':'Female','AgeCategory':'Age 45 to 49','GeneralHealth':'Good','HeightInMeters':1.65,'WeightInKilograms':65,'BMI':23.9,'HadDiabetes':'Yes','HadKidneyDisease':'No','SmokerStatus':'Never smoked','ECigaretteUsage':'Never used'}
analysis={'general_information':{'age_category':'Age 45 to 49','sex':'Female','general_health':'Good','fields':{}},'bmi_analysis':{'height_m':1.65,'weight_kg':65,'recorded_bmi':23.9,'calculated_bmi':23.9,'difference':0.0,'status':'calculated'},'reported_conditions':{'cardiovascular':{'fields':{},'reported_yes':[],'reported_no':[],'positive_count':0,'negative_count':0,'unknown_count':0},'other_conditions':{'fields':{'HadDiabetes':{'interpretation':'reported_yes'},'HadKidneyDisease':{'interpretation':'reported_no'}},'reported_yes':['HadDiabetes'],'reported_no':['HadKidneyDisease'],'positive_count':1,'negative_count':1,'unknown_count':0}}}
labs=[{'analyte':'glucose','display_name':'Glucose','value':112.3,'unit':'mg/dL','simulated_date':'2026-12-08','source':'synthetic_demo','is_synthetic':1,'not_for_clinical_use':1}, {'analyte':'hba1c','display_name':'HbA1c','value':6.2,'unit':'%','simulated_date':'2026-12-08','source':'synthetic_demo','is_synthetic':1,'not_for_clinical_use':1}]
meds=[{'condition_field':'HadDiabetes','medication_class':'Classe antidiabétique orale','demonstration_note':'Exemple fictif uniquement.','source':'synthetic_demo','is_synthetic':1,'not_for_clinical_use':1}]
tool_results={
 'patient_lookup':{'status':'success','patient':patient},
 'data_analysis':{'status':'success','analysis':analysis},
 'get_history':{'status':'not_available'},
 'validate_data':{'validation_status':'valid','total_issues':0},
 'get_lab_results':{'status':'synthetic_demo_only','real_data':{'status':'not_available','lab_results':None},'synthetic_data':{'status':'available','lab_results':labs,'source':'synthetic_demo','is_synthetic':True,'not_for_clinical_use':True}},
 'get_medications':{'status':'synthetic_demo_only','real_data':{'status':'not_available','medications':None},'synthetic_data':{'status':'available','medications':meds,'source':'synthetic_demo','is_synthetic':True,'not_for_clinical_use':True}}
}
sections=build_deterministic_sections('1',tool_results)
claims=build_claims(tool_results)
report={'patient_id':'1','sections':sections,'claims':claims}
res=verifier(report,tool_results)
assert res['verification']['status']=='valid',res
assert len([c for c in claims if c['source_tools']==['get_lab_results']])==4
assert any('PAS DES PRESCRIPTIONS' in s['content'] for s in sections if s['title']=='Médicaments')
# Un marqueur synthétique altéré doit échouer.
bad_tools={**tool_results,'get_lab_results':{**tool_results['get_lab_results'],'synthetic_data':{**tool_results['get_lab_results']['synthetic_data'],'lab_results':[dict(labs[0],not_for_clinical_use=0),labs[1]]}}}
bad_report={'patient_id':'1','sections':build_deterministic_sections('1',bad_tools),'claims':build_claims(bad_tools)}
bad=verifier(bad_report,bad_tools)
assert bad['verification']['status']=='invalid',bad
# Une révision qui supprime les mentions de sécurité doit échouer, même si les affirmations sont inchangées.
rev={**report,'sections':[dict(x) for x in sections], 'revision_metadata':{'method':'ollama_editorial_rewrite','claims_locked':True,'revision_number':1,'revision_history':[{}]}}
for sec in rev['sections']:
 if sec['title']=='Résultats biologiques': sec['content']='Glucose : 112.3 mg/dL.'
revres=verifier(rev,tool_results)
assert revres['verification']['status']=='invalid',revres
print('PASS: valid synthetic report accepted; bad marker rejected; revision removing warning rejected.')
print('claims:',len(claims),'sections:',len(sections))
