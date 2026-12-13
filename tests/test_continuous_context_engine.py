"""Independent-target and elapsed-time contracts for the revised raw-data tests."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest

from validation_studio import engine
from validation_studio.features import extract_features, feature_spec
from validation_studio.motion_features import build_motion_features
from validation_studio.importance import heldout_multiscale_importance


@pytest.fixture
def revised(tmp_path):
    rows = []
    start = pd.Timestamp('2024-08-13T12:00:00.181Z')
    for animal in range(1,5):
        for second in range(40):
            count = 9 if second%2 else 11
            for sample in range(count):
                elapsed = second+round(sample/count,3)
                label = ('0' if second < 5 or second >= 35 else 'Running' if second < 12 else
                         'Trotting' if second < 19 else 'Vigilance' if second < 27 else 'Resting')
                rows.append({'animal':f'DT{animal}','session':f'file{animal}', 'label':label,
                    'time':(start+pd.Timedelta(round(elapsed*1000),unit='ms')).isoformat(),
                    'ax':.4*np.sin(2*np.pi*1.7*elapsed)+animal*.01,
                    'ay':.1*np.cos(2*np.pi*.4*elapsed), 'az':1+.03*np.sin(elapsed/3),
                    'mx':20+np.sin(elapsed/5),'my':2+np.cos(elapsed/7),'mz':30+np.sin(elapsed/9)})
    raw=pd.DataFrame(rows)
    path=tmp_path/'raw.csv'; raw.to_csv(path,index=False)
    config=engine.default_config()
    config.update(timestamp_policy='exact_elapsed', unlabelled_policy='context_only',other_policy='exclude', expected_animals=4,input_stage='raw')
    config['columns'].update(animal_id='animal',session='session',timestamp='time',label='label',acc_x='ax',acc_y='ay',acc_z='az',mag_x='mx',mag_y='my',mag_z='mz')
    config['features'].update(multitemporal='context_v1',motion='motion_v1')
    config['validation']['inner_splits']=2
    config['models']=['xgboost']
    return raw,path,config


def prepare(path, config, inference=False):
    frame,audit=engine._prepare(path,config,for_inference=inference)
    assert audit['ok'],audit['errors']
    return frame,audit


def test_actual_milliseconds_context_rows_and_labelled_duration_are_preserved(revised):
    raw,path,config=revised
    frame,audit=prepare(path,config)
    assert len(frame)==len(raw)
    np.testing.assert_array_equal(frame['_time_ns'],pd.to_datetime(raw['time'],utc=True).astype('int64'))
    first=frame.loc[frame['_animal']=='DT1']
    np.testing.assert_array_equal(first['_sample_end_ns'].to_numpy()[:-1],first['_time_ns'].to_numpy()[1:])
    assert '0' not in audit['summary']['modelled_classes']
    assert audit['summary']['unlabelled_context_rows']>0
    assert audit['summary']['recorded_hours']>audit['summary']['labelled_hours']
    assert len(engine._eligible(frame,config))==len(frame)


def test_all_140_features_use_unlabelled_context_without_unlabelled_targets(revised):
    _,path,config=revised
    frame,_=prepare(path,config)
    batch=extract_features(frame,config)
    assert len(feature_spec(config))==140
    assert batch.X.shape[1]==140
    assert set(batch.y)=={'Running','Trotting','Vigilance','Resting'}
    assert not batch.meta['augmented_phase'].any()
    assert batch.meta['context_30s_fraction'].max()==1
    assert all(not any(word in name.lower() for word in ['animal','label','coverage','fraction','bout']) for name in batch.X)
    assert engine._verify_feature_isolation(frame,batch,config)['passed']


def test_unlabelled_sensor_context_changes_context_but_not_distant_local_features(revised):
    raw,path,config=revised
    frame,_=prepare(path,config)
    before=extract_features(frame,config)
    changed=raw.copy(); mask=(changed['label']=='0') & (changed['animal']=='DT1')
    changed.loc[mask,'ax']+=10
    changed.to_csv(path,index=False)
    after_frame,_=prepare(path,config); after=extract_features(after_frame,config)
    center=before.meta['animal_id'].eq('DT1') & before.meta['timestamp'].str.contains('12:00:08.')
    assert center.sum()==1
    local=[x['feature'] for x in feature_spec(config) if not x['feature'].startswith(('ctx_','motion_'))]
    np.testing.assert_allclose(before.X.loc[center,local],after.X.loc[center,local],equal_nan=True)
    assert not np.allclose(before.X.loc[center,'ctx_30s__acc_magnitude_mean'],after.X.loc[center,'ctx_30s__acc_magnitude_mean'])
    np.testing.assert_array_equal(before.y,after.y)


@pytest.mark.parametrize('motion_source',['filtered','raw'])
def test_inference_features_are_annotation_blind_and_include_unlabelled_centers(revised,motion_source):
    raw,path,config=revised
    config['features']['motion_source']=motion_source
    frame,_=prepare(path,config); annotated=extract_features(frame,config)
    raw['label']='deliberately irrelevant text'; raw.to_csv(path,index=False)
    unlabelled,_=prepare(path,config,True); inference=extract_features(unlabelled,config)
    assert len(inference.X)>len(annotated.X)
    keys=['animal_id','session_id','window_start_ns']
    left=annotated.meta[keys].merge(inference.meta[keys].reset_index(),on=keys,how='left')['index']
    assert left.notna().all()
    np.testing.assert_allclose(annotated.X,inference.X.iloc[left.astype(int)].reset_index(drop=True),equal_nan=True)


@pytest.mark.parametrize('motion_source',['filtered','raw'])
def test_outer_and_inner_context_remain_with_their_animals(revised,motion_source):
    raw,path,config=revised
    config['features']['motion_source']=motion_source
    frame,_=prepare(path,config)
    fold,train,test,gap=engine._folds(engine._eligible(frame,config),config)[0]
    before=extract_features(train,config)
    raw.loc[raw['animal']=='DT1',['ax','ay','az']]*=100
    raw.to_csv(path,index=False); changed,_=prepare(path,config)
    _,new_train,_,_=engine._folds(engine._eligible(changed,config),config)[0]
    after=extract_features(new_train,config)
    np.testing.assert_allclose(before.X,after.X,equal_nan=True)
    for _,a,b,_ in engine._folds(train,config,inner=True):
        assert set(a['_animal']).isdisjoint(b['_animal'])
        assert engine._verify_feature_isolation(a,extract_features(a,config),config)['passed']
        assert engine._verify_feature_isolation(b,extract_features(b,config),config)['passed']


def test_fold_class_diagnostics_separate_unlabelled_raw_context_from_targets(revised):
    _,path,config=revised
    frame,_=prepare(path,config)
    original=engine._folds(frame,config)[0]
    summary=engine._fold_summary(original,config)
    assert '0' in summary['raw_annotation_train_classes']
    assert '0' not in summary['train_classes']+summary['test_classes']+summary['missing_training_classes']
    config['label_pooling']='locomotion'
    pooled=engine._fold_summary(original,config)
    assert 'Fast locomotion' in pooled['train_classes']
    assert 'Running' not in pooled['train_classes']
    assert pooled['train_row_hash']==summary['train_row_hash']
    assert pooled['test_row_hash']==summary['test_row_hash']
    for inner in engine._folds(original[1],config,inner=True):
        inner_summary=engine._fold_summary(inner,config,inner=True)
        assert '0' not in inner_summary['train_classes']+inner_summary['test_classes']


def test_rare_phases_are_training_only_and_original_class_mass_is_preserved(revised):
    _,path,config=revised
    frame,_=prepare(path,config); original=extract_features(frame,config)
    config['training']['rare_phase_augmentation']=True
    training=extract_features(frame,config,training=True)
    test=extract_features(frame,config)
    pd.testing.assert_frame_equal(original.X,test.X)
    pd.testing.assert_frame_equal(original.meta,test.meta)
    augmented=training.meta['augmented_phase'].to_numpy()
    assert augmented.any()
    assert set(training.y[augmented]) <= {'Running','Trotting'}
    assert len(training.X)<=4*len(original.X)
    weights,audit=engine._training_weights(training,config)
    for label,count in pd.Series(original.y).value_counts().items():
        assert weights[training.y==label].sum()==pytest.approx(count)
        assert audit['original_class_counts'][label]==count
    assert engine._verify_feature_isolation(frame,training,config)['passed']


def test_mild_weights_use_unaugmented_training_support(revised):
    _,path,config=revised
    frame,_=prepare(path,config)
    config['training']['class_weight']='mild'
    original=extract_features(frame,config,training=True)
    _,before=engine._training_weights(original,config)
    config['training']['rare_phase_augmentation']=True
    dense=extract_features(frame,config,training=True)
    weights,after=engine._training_weights(dense,config)
    assert before['original_class_counts']==after['original_class_counts']
    assert before['class_multiplier_before_normalization']==after['class_multiplier_before_normalization']
    assert max(after['class_multiplier_before_normalization'].values())<=2
    assert before['effective_class_mass']==pytest.approx(after['effective_class_mass'])
    assert weights.sum()==pytest.approx(len(original.y))


def test_pooling_preserves_original_seven_class_target_eligibility(revised):
    raw,path,config=revised
    # Put a Running/Trotting boundary inside a1s target rather than on its edge.
    raw.loc[(raw['animal']=='DT1') & raw['time'].str.contains('12:00:11.'),'label']='Trotting'
    raw.loc[(raw['animal']=='DT1') & raw['time'].str.contains('12:00:11.181'),'label']='Running'
    raw.to_csv(path,index=False)
    frame,_=prepare(path,config); seven=extract_features(frame,config)
    config['label_pooling']='locomotion'; pooled=extract_features(frame,config)
    pd.testing.assert_frame_equal(seven.X,pooled.X)
    assert seven.meta['raw_start_row'].tolist()==pooled.meta['raw_start_row'].tolist()
    assert seven.meta['raw_end_row'].tolist()==pooled.meta['raw_end_row'].tolist()
    assert 'Fast locomotion' in pooled.y and 'Running' not in pooled.y
    assert len(seven.y)==len(pooled.y)


def test_recording_gap_never_supplies_motion_or_context_to_other_side(revised):
    raw,path,config=revised
    raw.loc[raw['time']>='2024-08-13T12:00:20.181+00:00','time']=pd.to_datetime(raw.loc[raw['time']>='2024-08-13T12:00:20.181+00:00','time'],utc=True).add(pd.Timedelta(seconds=60)).astype(str)
    raw.to_csv(path,index=False); frame,_=prepare(path,config); before=extract_features(frame,config)
    raw.loc[pd.to_datetime(raw['time'],utc=True,format='mixed')>=pd.Timestamp('2024-08-13T12:01:20Z'),'ax']+=100
    raw.to_csv(path,index=False); changed,_=prepare(path,config); after=extract_features(changed,config)
    first_half=pd.to_datetime(before.meta['timestamp'],utc=True)<pd.Timestamp('2024-08-13T12:00:20Z')
    np.testing.assert_allclose(before.X.loc[first_half],after.X.loc[first_half],equal_nan=True)
    assert engine._verify_feature_isolation(frame,before,config)['passed']


def test_motion_periodicity_uses_elapsed_time_and_rejects_clipped_support():
    times=np.arange(0,30,.1)
    ns=np.rint(times*1e9).astype(np.int64)+1_700_000_000_000_000_000
    acc=np.column_stack([1+.3*np.sin(2*np.pi*2*times),np.zeros(len(times)),np.zeros(len(times))])
    static=np.zeros_like(acc)
    start=ns[0]+np.array([0,10])*1_000_000_000
    values,meta,_,_=build_motion_features(ns,ns+100_000_000,acc,static,start,start+1_000_000_000)
    assert np.isnan(values['motion_10s__dominant_frequency'][0])
    assert meta['motion_10s_fraction'][0]<.8
    assert values['motion_10s__dominant_frequency'][1]==pytest.approx(2,abs=.11)
    assert values['motion_3s__dominant_frequency'][1]==pytest.approx(2,abs=.34)
    assert np.isnan(values['motion_1s__static_direction_dispersion']).all()


def test_parallel_motion_blocks_preserve_mixed_and_missing_windows():
    rng = np.random.default_rng(81)
    samples = 12_000
    edges = np.r_[0, np.cumsum(rng.integers(98_000_000, 102_000_000, samples))]
    start = np.arange(0, edges[-1] - 1_000_000_000, 1_000_000_000)
    acc = rng.normal(size=(samples, 3))
    static = rng.normal(size=acc.shape)
    # Exercise the all-missing, partially missing and complete direction paths.
    static[420:460] = 0
    args = edges[:-1], edges[1:], acc, static, start, start + 1_000_000_000
    kwargs = {"relative_posture": True, "raw_gait_acc": acc + .01}
    reference = build_motion_features(*args, **kwargs)
    parallel = build_motion_features(*args, **kwargs, workers=2)
    for expected, actual in zip(reference[:2], parallel[:2]):
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    for expected, actual in zip(reference[2:], parallel[2:]):
        np.testing.assert_array_equal(actual, expected)

    times = edges[:-1] / 1e9
    lengths = np.linalg.norm(static, axis=1)
    products = lengths[1:] * lengths[:-1]
    cosines = np.divide((static[1:] * static[:-1]).sum(axis=1), products,
                        out=np.full_like(products, np.nan), where=products > 1e-12)
    turns = np.r_[np.nan, np.degrees(np.arccos(np.clip(cosines, -1, 1))) / np.diff(times)]
    for i in range(39, 49):
        in_window = (edges[:-1] >= start[i]) & (edges[:-1] < start[i] + 1_000_000_000)
        measured = turns[in_window & ~np.isnan(turns)]
        expected = np.percentile(measured, 95) if len(measured) else np.nan
        np.testing.assert_equal(parallel[0]["motion_1s__direction_turn_p95"][i], expected)


def test_raw_motion_branch_preserves_impulse_without_changing_original_104_predictors(revised):
    raw,path,config=revised
    raw[['ax','ay','az']]=[0.,0.,1.]
    pulse=raw.index[raw['animal'].eq('DT1')][85]
    raw.loc[pulse,'ax']=20.
    raw.to_csv(path,index=False)
    frame,_=prepare(path,config)
    filtered=extract_features(frame,config)
    filtered_spec=feature_spec(config)
    config['features']['motion_source']='raw'
    recorded=extract_features(frame,config)
    assert len(feature_spec(config))==140
    original=[name for name in filtered.X if not name.startswith('motion_')]
    assert len(original)==104
    pd.testing.assert_frame_equal(filtered.X[original],recorded.X[original])
    np.testing.assert_array_equal(filtered.y,recorded.y)
    for column in ['raw_start_row','raw_end_row','window_start_ns','window_end_ns']:
        np.testing.assert_array_equal(filtered.meta[column],recorded.meta[column])
    center=recorded.meta['animal_id'].eq('DT1') & recorded.meta['timestamp'].str.contains('12:00:08.')
    assert center.sum()==1
    raw_range=recorded.X.loc[center,'motion_1s__acc_magnitude_range'].iloc[0]
    filtered_range=filtered.X.loc[center,'motion_1s__acc_magnitude_range'].iloc[0]
    assert raw_range==pytest.approx(np.sqrt(20**2+1)-1)
    assert raw_range>1.8*filtered_range
    assert engine._verify_feature_isolation(frame,recorded,config)['passed']
    assert recorded.meta['motion_source'].eq('raw').all()
    assert recorded.diagnostics['motion']['smoothing_samples']==1
    raw_spec=feature_spec(config)
    assert filtered_spec[:104]==raw_spec[:104]
    assert all(item['motion_source']=='raw' and item['smoothing_samples']==1 for item in raw_spec[104:])


def test_full_group_importance_keeps_rare_class_support_and_signed_losses():
    from validation_studio.features import FeatureBatch
    X=pd.DataFrame({'x':[-1.,-2.,-3.,1.,2.,3.],'z':[-2.,-4.,-6.,2.,4.,6.]})
    y=np.array(['Running']*3+['Vigilance']*3)
    batch=FeatureBatch(X,y,pd.DataFrame(),{})
    # Deliberately wrong classifier: permutation can improve it, so signed
    # negative losses must survive instead of being clipped away.
    def predict(bundle,table,classes):
        return np.where(table['x']<0,'Vigilance','Running'),None
    config=engine.default_config(); config['importance'].update(repeats=3,max_samples=1)
    spec=[{'feature':'x','family':'acceleration'},{'feature':'z','family':'acceleration'}]
    rows=heldout_multiscale_importance({'feature_names':['x','z']},batch,['Running','Vigilance'],config,1,'xgboost',lambda:None,predict,spec)
    full=[r for r in rows if r['scope']!='feature']
    individual=[r for r in rows if r['scope']=='feature']
    assert all(r['support']==3 and r['n_evaluated']==6 for r in full)
    assert any(r['macro_f1_drop']<0 for r in full)
    assert any(r['support']==0 and r['f1_drop'] is None for r in individual)
    assert all(r['full_heldout_class_support']==3 for r in individual)


@pytest.mark.parametrize('change',[{'unlabelled_policy':'invalid'},{'label_pooling':'invalid'},{'training':{'class_weight':'huge'}},{'timestamp_policy':'exact'},
    {'features':{'motion_source':'invalid'}},{'features':{'motion_source':'raw','motion':'off'}},
    {'features':{'motion_source':'raw'},'input_stage':'preprocessed'}])
def test_revised_modes_fail_closed_for_unsupported_configs(revised,change):
    _,_,config=revised
    config=engine._merge(config,change)
    assert engine._config_errors(config)


def test_small_real_nested_xgboost_exports_target_support_models_and_signed_importance(revised,tmp_path,monkeypatch):
    import joblib
    _,path,config=revised
    config['training'].update(rare_phase_augmentation=True,class_weight='mild')
    config['label_pooling']='locomotion'
    config['tuning'].update(trials=1,threads=1)
    config['importance'].update(enabled=True,detail='multiscale',repeats=1,max_samples=10)
    config['uncertainty']['bootstrap_repeats']=3
    monkeypatch.setattr(engine,'_suggest_params',lambda trial,name:{'n_estimators':8,'max_depth':2,'learning_rate':.1})
    output=tmp_path/'nested'
    result=engine.run_validation(path,config,output)
    assert result['status']=='completed'
    predictions=pd.read_csv(output/'predictions_oof.csv')
    assert set(predictions['label'])=={'Fast locomotion','Vigilance','Resting'}
    assert not predictions['augmented_phase'].any()
    assert predictions.groupby('animal_id')['fold'].nunique().eq(1).all()
    assert predictions.groupby('fold')['animal_id'].nunique().eq(1).all()
    importance=pd.read_csv(output/'importance_raw.csv')
    assert set(importance['scope'])=={'sensor_family','context_scale','feature'}
    assert (output/'importance_summary.csv').is_file()
    full=importance.loc[importance['scope']!='feature']
    assert full['support'].equals(full['full_heldout_class_support'])
    model=joblib.load(output/'models/xgboost_fold_01.joblib')
    assert len(model['feature_definitions'])==140
    assert model['training_balance']['expanded_targets']>model['training_balance']['original_targets']
    assert '0' not in model['classes']
