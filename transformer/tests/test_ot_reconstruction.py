"""CPU-only synthetic tests; never train on the real patient cohort.
Run: python -m unittest discover -s transformer/tests -p test_ot_reconstruction.py
"""
import contextlib
import copy
import csv
import io
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from dataset import PatientDataset, load_config
from train_ot_reconstruction import (
    OTReconstructionModel, evaluate, interval_kl, make_optimizer,
    restore_checkpoint, run_training, train_epoch, training_settings,
)


def fixture(directory):
    data = directory / "synthetic-data"; data.mkdir()
    pd.DataFrame({"cluster_number": [10, 20]}).to_csv(data / "states.csv", index=False)
    for name, days in (("patient-A", [0, 4, 19]), ("patient-B", [1, 9])):
        destination = data / name; destination.mkdir()
        q = np.array([[.8, .2], [.3, .7]])
        initial = np.array([.6, .4]); plans = []; proportions = initial
        for _ in range(len(days)-1):
            plan = proportions[:, None] * q; plans.append(plan); proportions = plan.sum(0)
        rows = []
        for path_id, sequence in enumerate(itertools.product(range(2), repeat=len(days))):
            row = {"path_id": path_id, "patient_id": name}
            weight = initial[sequence[0]]
            for t, day in enumerate(days): row[f"state_day{day}"] = [10, 20][sequence[t]]
            for t, (a,b) in enumerate(zip(days,days[1:])):
                i,j = sequence[t:t+2]
                row[f"conditional_prob_day{a}_to_day{b}"] = q[i,j]
                row[f"mass_day{a}_to_day{b}"] = plans[t][i,j]
                weight *= q[i,j]
            row["path_mass"] = weight; rows.append(row)
        pd.DataFrame(rows).to_csv(destination / "paths.csv", index=False)
    config = {
        "data_dir": str(data), "seed": 42,
        "Encoder": {"state_dim":4,"transition_dim":4,"transition_hidden_dim":4,
                    "n_heads":2,"encoder_layers":2,"ffn_dim":16,"dropout":0.0,"path_chunk_size":3},
        "PatientAggregator": {"summary_slots":2,"n_heads":1,"dropout":0.0},
        "Decoder": {"n_heads":1,"decoder_layers":1,"ffn_dim":16,"dropout":0.0,"gap_hidden_dim":4},
        "Dataset": {"time_scale":100},
        "train_ot_reconstruction": {
            "optimizer":"adamw","learning_rate":.001,"weight_decay":.0001,
            "betas":[.9,.999],"eps":1e-8,"max_epochs":2,"gradient_clip":1e6,
            "eval_every":1,"early_stopping_patience":100,"early_stopping_min_delta":0.,
            "target_max_interval_kl":None,"scheduler":"none",
            "model_root":str(directory/'model'),"results_root":str(directory/'results')},
    }
    return config, PatientDataset(data,100)


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ot-reconstruction-tests-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config, self.dataset = fixture(self.root)
        self.samples = [self.dataset[i] for i in range(len(self.dataset))]
        torch.manual_seed(42)

    def test_joint_normalization_kl_and_shared_embedding(self):
        model = OTReconstructionModel(2,self.config)
        self.assertIs(model.encoder.state_embedding, model.decoder.state_embedding)
        result = model(self.samples)
        for sample in self.samples:
            pred = result[sample['patient']]['log_prob']
            self.assertEqual(tuple(pred.shape),(len(sample['days'])-1,2,2))
            torch.testing.assert_close(pred.exp().sum((-2,-1)),torch.ones(len(pred),dtype=torch.float64))
        # Zero target entries must have finite, correct contributions.
        p=torch.tensor([[[.2,.8],[0.,0.]]],dtype=torch.float64)
        q=torch.tensor([[[.1,.4],[.2,.3]]],dtype=torch.float64).log()
        torch.testing.assert_close(interval_kl(q,p),torch.tensor([np.log(2)],dtype=torch.float64))
        params=[p for group in make_optimizer(model,training_settings(self.config)).param_groups for p in group['params']]
        self.assertEqual(len(params),len({id(p) for p in params}))

    def test_accumulation_equals_mean_objective(self):
        first=OTReconstructionModel(2,self.config);second=OTReconstructionModel(2,self.config)
        second.load_state_dict(first.state_dict())
        settings=training_settings(self.config)
        opt1=make_optimizer(first,settings);opt2=make_optimizer(second,settings)
        train_epoch(first,self.samples,opt1,torch.device('cpu'),1e6)
        second.train();opt2.zero_grad(set_to_none=True)
        predictions=second(self.samples)
        loss=sum(interval_kl(predictions[s['patient']]['log_prob'],s['target']).mean() for s in self.samples)/len(self.samples)
        loss.backward();opt2.step()
        for a,b in zip(first.parameters(),second.parameters()):
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        for name in ('encoder','aggregator','decoder','ot_head'):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(first,name).parameters()))
        self.assertTrue(all(int(state['step'])==1 for state in opt1.state.values()))

    def run_quietly(self,config,name):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_training(config,'cpu',name)

    def test_artifacts_roundtrip_and_overwrite_guard(self):
        result=self.run_quietly(self.config,'max-epochs')
        self.assertEqual(result['metadata']['stop_reason'],'max_epochs')
        self.assertEqual(result['metadata']['last_epoch'],2)
        model_dir=result['model_directory'];out=result['results_directory']
        self.assertEqual({p.name for p in model_dir.iterdir()},{'best.pt','last.pt'})
        self.assertEqual({p.name for p in out.iterdir()},{'summary.csv','history.csv','figures','internal'})
        from PIL import Image
        for name in ('loss_curve.png','patient_loss_curves.png'):
            with Image.open(out/'figures'/name) as image:
                self.assertGreater(image.width,500);image.verify()
        with (out/'history.csv').open() as handle:
            history=list(csv.DictReader(handle))
        self.assertEqual([int(r['epoch']) for r in history],[0,1,2])
        restored,checkpoint=restore_checkpoint(model_dir/'best.pt')
        self.assertIs(restored.encoder.state_embedding,restored.decoder.state_embedding)
        evaluation,_=evaluate(restored,self.samples,torch.device('cpu'))
        self.assertAlmostEqual(evaluation['mean_kl'],checkpoint['metrics']['mean_kl'],places=12)
        newopt=make_optimizer(restored,training_settings(self.config));newopt.load_state_dict(checkpoint['optimizer'])
        with np.load(out/'internal/details.npz',allow_pickle=False) as details:
            self.assertEqual(details['patient_ids'].tolist(),['patient-A','patient-B'])
            restored.eval()
            with torch.no_grad(): predictions=restored(self.samples)
            for i,sample in enumerate(self.samples):
                np.testing.assert_allclose(details[f'patient_{i}__hidden'],predictions[sample['patient']]['hidden'].numpy(),atol=1e-7)
                np.testing.assert_allclose(details[f'patient_{i}__prediction'].sum((1,2)),1,atol=1e-12)
                np.testing.assert_array_equal(details[f'patient_{i}__edge_id'],np.arange((len(sample['days'])-1)*4))
        metadata=json.loads((out/'internal/metadata.json').read_text())
        self.assertEqual(metadata['status'],'completed')
        with self.assertRaises(FileExistsError):self.run_quietly(self.config,'max-epochs')

    def test_stopping_conditions(self):
        early=copy.deepcopy(self.config)
        early['train_ot_reconstruction'].update(max_epochs=5,early_stopping_patience=1,early_stopping_min_delta=1e6)
        result=self.run_quietly(early,'early-stop')
        self.assertEqual(result['metadata']['stop_reason'],'early_stopping')
        self.assertEqual(result['metadata']['last_epoch'],1)
        quality=copy.deepcopy(self.config)
        quality['train_ot_reconstruction']['target_max_interval_kl']=100
        result=self.run_quietly(quality,'quality-stop')
        self.assertEqual(result['metadata']['stop_reason'],'target_max_interval_kl')
        self.assertEqual(result['metadata']['last_epoch'],0)

    def test_clean_config_loading(self):
        path=self.root/'config.json'
        path.write_text(json.dumps(self.config))
        loaded=load_config(path)
        self.assertEqual(loaded['Dataset']['time_scale'],100)
        self.assertNotIn('model',loaded)
        self.assertNotIn('output_dir',loaded)
        self.assertEqual(Path(loaded['data_dir']),self.dataset.directory)
        del loaded['Dataset']
        path.write_text(json.dumps(loaded))
        with self.assertRaises(ValueError):load_config(path)

    def test_invalid_settings(self):
        for key,value in [('max_epochs',0),('learning_rate',-1),('scheduler','unknown')]:
            config=copy.deepcopy(self.config);config['train_ot_reconstruction'][key]=value
            with self.assertRaises(ValueError):training_settings(config)


if __name__=='__main__':
    unittest.main()
