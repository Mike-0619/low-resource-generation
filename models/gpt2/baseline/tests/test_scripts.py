"""Independent job scripts: root-relative execution and environment regressions."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[4]
PREPARATION_SIZES = {
    "English": ("10M", "100M"),
    "German": ("10M", "108M"),
    "Turkish": ("10M", "100M"),
}
EXPECTED = {}
for language, sizes in PREPARATION_SIZES.items():
    script_dir = f"models/gpt2/baseline/scripts/{language}"
    for size in sizes:
        for stage, module, exports in (
            ("prepare", "data.clean_dataset", {}),
            ("tokenizer", "data.train_tokenizer", {"RAYON_NUM_THREADS": "4"}),
            ("train", "training.train", {"OMP_NUM_THREADS": "8"}),
        ):
            EXPECTED[f"{script_dir}/{size}/{stage}.slurm"] = {
                "commands": [["python", "-u", "-m", f"src.{module}", "--config",
                              f"configs/{language}/{size}.yaml"]],
                "exports": exports,
            }

class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='independent scripts ', dir=os.environ.get('XDG_CACHE_HOME'))
        self.addCleanup(self.temporary.cleanup)
        self.temp = Path(self.temporary.name)
        self.workspace = self.temp / 'workspace with spaces'
        self.root = self.workspace / 'Projects/project with spaces'
        self.home = self.temp / 'home with spaces'
        self.cache = self.home / '.cache'
        self.default_datasets = self.cache / 'huggingface/datasets'
        for directory in ['.venv/bin', 'fixture-bin', 'models/gpt2/baseline']:
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        for relative in EXPECTED:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        self.dotenv = self.root / '.env'
        self.dotenv.write_text((ROOT / '.env.example').read_text().replace(
            '${OPENAI_API_KEY:-}', '${OPENAI_API_KEY:-DOTENV_FIXTURE_MARKER}'))
        self.activate = self.root / '.venv/bin/activate'
        self.activate.write_text('export VIRTUAL_ENV="$PWD/.venv"\n')
        self.uv = self.root / 'fixture-bin/uv'
        self.uv.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
print(json.dumps({'args':sys.argv[1:], 'cwd':os.getcwd(),
 'venv':os.environ.get('VIRTUAL_ENV'), 'corpus':os.environ.get('CORPUS_ROOT'),
 'cache':os.environ.get('HF_HOME'), 'datasets':os.environ.get('HF_DATASETS_CACHE'),
 'api_url':os.environ.get('OPENAI_BASE_URL'),
 'xdg_cache':os.environ.get('XDG_CACHE_HOME'), 'uv_cache':os.environ.get('UV_CACHE_DIR'),
 'bytecode':os.environ.get('PYTHONDONTWRITEBYTECODE'),
 'api':os.environ.get('OPENAI_API_KEY') in ['DOTENV_FIXTURE_MARKER','EXPORTED_FIXTURE_MARKER'],
 'api_override':os.environ.get('OPENAI_API_KEY')=='EXPORTED_FIXTURE_MARKER',
 'task_env':{k:os.environ[k] for k in ['HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','OMP_NUM_THREADS','RAYON_NUM_THREADS','CUDA_VISIBLE_DEVICES'] if k in os.environ}}))
sys.exit(int(os.environ.get('FIXTURE_EXIT','0')))
''')
        self.uv.chmod(0o700)
        self.env = {'HOME':str(self.home), 'PATH':str(self.uv.parent)+':'+os.defpath}

    def execute(self, relative, extra=None, spooled=False, code=0, cwd=None, args=()):
        script = self.root / relative
        if spooled:
            copied = self.temp / 'slurm_script'
            shutil.copyfile(script, copied)
            script = copied
        result = subprocess.run(['bash', str(script), *args],
            cwd=cwd or self.root, env={**self.env, **(extra or {})}, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, code, result.stderr)
        for secret in ['DOTENV_FIXTURE_MARKER', 'EXPORTED_FIXTURE_MARKER']:
            self.assertNotIn(secret, result.stdout + result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]

    def test_slurm_resources_preserve_gpu_requests(self):
        script_root = ROOT / "models/gpt2/baseline/scripts"
        self.assertEqual({path.relative_to(ROOT).as_posix() for path in script_root.rglob("*.slurm")},
                         set(EXPECTED))
        for relative in EXPECTED:
            gpu = Path(relative).name == "train.slurm"
            lines = (ROOT / relative).read_text().splitlines()
            requests = [line for line in lines if line.startswith('#SBATCH --gres=')]
            self.assertEqual(len(requests), int(gpu))
            if gpu:
                self.assertRegex(requests[0], r'^#SBATCH --gres=gpu(?::[^:\s]+)?:1$')
            language, size, filename = Path(relative).parts[-3:]
            log = f"models/gpt2/baseline/logs/{language}/{size}/{Path(filename).stem}/%j"
            self.assertIn(f"#SBATCH --output={log}.out", lines)
            self.assertIn(f"#SBATCH --error={log}.err", lines)

    def test_public_environment_and_literal_slurm_directives(self):
        for relative in ('.env.example', 'README.md', 'tasks/paraphrase/README.md'):
            text = (ROOT / relative).read_text()
            for prefix in ('/dss/', '/storage/nobackup/', '/storage/home/'):
                self.assertNotIn(prefix, text)
        scripts = [*ROOT.glob('models/gpt2/*/scripts/**/*.slurm'),
                   *ROOT.glob('tasks/*/scripts/**/*.slurm')]
        for script in scripts:
            with self.subTest(script=str(script.relative_to(ROOT))):
                for line in script.read_text().splitlines():
                    if line.startswith('#SBATCH'):
                        self.assertNotIn('$', line)

    def test_training_host_memory_matches_corpus_size(self):
        for language, sizes in PREPARATION_SIZES.items():
            for size in sizes:
                with self.subTest(language=language, size=size):
                    script = f"models/gpt2/baseline/scripts/{language}/{size}/train.slurm"
                    lines = (ROOT / script).read_text().splitlines()
                    self.assertEqual([line for line in lines if line.startswith("#SBATCH --mem=")],
                                     ["#SBATCH --mem=" + ("16G" if size == "10M" else "64G")])

    def test_all_jobs_direct_and_slurm_copies(self):
        for relative, expected in EXPECTED.items():
            for spooled in [False, True]:
                with self.subTest(script=relative, spooled=spooled):
                    args = ['42'] if relative.endswith('/train.slurm') else []
                    flags = ['--seed', *args] if args else []
                    records = self.execute(relative, spooled=spooled, args=args)
                    self.assertEqual([r['args'] for r in records],
                                     [['run','--active','--no-sync'] + command + flags for command in expected['commands']])
                    for record in records:
                        self.assertEqual(record['cwd'],str(self.root / 'models/gpt2/baseline'))
                        self.assertEqual(record['venv'],str(self.root / '.venv'))
                        self.assertEqual(record['task_env'],expected['exports'])
                        self.assertTrue(record['api'])

    def test_seed_forwarding(self):
        for job, expected in EXPECTED.items():
            if not job.endswith("/train.slurm"):
                continue
            for seed in ("42", "43", "44", "043", "45", "abc"):
                with self.subTest(job=job, seed=seed):
                    record, = self.execute(job, args=[seed], spooled=True,
                                           extra={"FIXTURE_EXIT": "23"}, code=23)
                    self.assertEqual(record["args"], ["run", "--active", "--no-sync",
                                     *expected["commands"][0], "--seed", seed])
            for args in ([], ["43", "44"]):
                with self.subTest(job=job, invalid_args=args):
                    self.assertEqual(self.execute(job, args=args, code=2), [])

    def test_prepare_propagates_the_cleaning_exit_status(self):
        for relative, expected in EXPECTED.items():
            if relative.endswith("/prepare.slurm"):
                with self.subTest(script=relative):
                    records = self.execute(relative, extra={"FIXTURE_EXIT": "23"}, code=23)
                    command, = expected["commands"]
                    self.assertEqual([r["args"] for r in records],
                                     [["run", "--active", "--no-sync", *command]])

    def test_environment_defaults_and_exported_overrides(self):
        job = next(iter(EXPECTED))
        record = self.execute(job)[0]
        self.assertEqual(record['corpus'], str(self.home / 'Corpora'))
        self.assertEqual(record['xdg_cache'], str(self.cache))
        self.assertEqual(record['uv_cache'], str(self.cache / 'uv'))
        self.assertEqual(record['cache'], str(self.cache / 'huggingface'))
        self.assertEqual(record['datasets'], str(self.default_datasets))
        self.assertEqual(record['bytecode'], '1')
        self.assertEqual(record['api_url'], 'https://openrouter.ai/api/v1')
        shared_cache = str(self.cache / 'alternate cache')
        record = self.execute(job, extra={'XDG_CACHE_HOME': shared_cache})[0]
        self.assertEqual(record['xdg_cache'], shared_cache)
        self.assertEqual(record['uv_cache'], str(Path(shared_cache) / 'uv'))
        self.assertEqual(record['cache'], str(Path(shared_cache) / 'huggingface'))
        self.assertEqual(record['datasets'], str(Path(shared_cache) / 'huggingface/datasets'))
        overrides = {
            'XDG_CACHE_HOME': shared_cache,
            'HF_HOME': str(self.cache / 'custom/hf'),
            'HF_DATASETS_CACHE': str(self.cache / 'custom/datasets'),
            'UV_CACHE_DIR': str(self.cache / 'custom/uv'),
            'CORPUS_ROOT': str(self.temp / 'custom/corpora'),
            'OPENAI_API_KEY': 'EXPORTED_FIXTURE_MARKER',
            'OPENAI_BASE_URL': 'https://provider.example/v1',
            'PYTHONDONTWRITEBYTECODE': '1',
        }
        record = self.execute(job, extra=overrides)[0]
        self.assertEqual(record['cache'], overrides['HF_HOME'])
        self.assertEqual(record['datasets'], overrides['HF_DATASETS_CACHE'])
        self.assertEqual(record['xdg_cache'], shared_cache)
        self.assertEqual(record['uv_cache'], overrides['UV_CACHE_DIR'])
        self.assertEqual(record['corpus'], overrides['CORPUS_ROOT'])
        self.assertEqual(record['bytecode'], '1')
        self.assertTrue(record['api_override'])
        self.assertEqual(record['api_url'], overrides['OPENAI_BASE_URL'])
        record = self.execute(job, extra={key: '' for key in overrides})[0]
        self.assertEqual(record['corpus'], str(self.home / 'Corpora'))
        self.assertEqual(record['xdg_cache'], str(self.cache))
        self.assertEqual(record['uv_cache'], str(self.cache / 'uv'))
        self.assertEqual(record['cache'], str(self.cache / 'huggingface'))
        self.assertEqual(record['datasets'], str(self.default_datasets))
        self.assertEqual(record['bytecode'], '1')
        self.assertEqual(record['api_url'], 'https://openrouter.ai/api/v1')
        self.assertTrue(record['api'])

    def test_cache_overrides_do_not_require_a_workspace(self):
        fields = {'XDG_CACHE_HOME': 'xdg_cache', 'UV_CACHE_DIR': 'uv_cache',
                  'HF_HOME': 'cache', 'HF_DATASETS_CACHE': 'datasets'}
        for variable, field in fields.items():
            with self.subTest(variable=variable):
                custom = str(self.temp / 'custom cache')
                record = self.execute(next(iter(EXPECTED)), extra={variable: custom})[0]
                self.assertEqual(record[field], custom)

    def test_missing_setup_stops_before_execution(self):
        job = next(iter(EXPECTED))
        text = self.dotenv.read_text(); self.dotenv.unlink()
        self.assertEqual(self.execute(job,code=1),[])
        self.dotenv.write_text(text)
        text = self.activate.read_text(); self.activate.unlink()
        self.assertEqual(self.execute(job,code=1),[])
        self.activate.write_text(text)
        self.uv.rename(self.uv.with_suffix('.disabled'))
        self.assertEqual(self.execute(job,code=127),[])

    def test_child_and_environment_failures_propagate(self):
        jobs = [job for job in EXPECTED if job.endswith(("/tokenizer.slurm", "/train.slurm"))]
        for job in jobs:
            for spooled in (False, True):
                with self.subTest(job=job, spooled=spooled):
                    args = ["42"] if job.endswith("/train.slurm") else []
                    records = self.execute(job, extra={"FIXTURE_EXIT": "23"}, spooled=spooled, code=23, args=args)
                    self.assertEqual(len(records), 1)
        self.activate.write_text('return 17\n')
        self.assertEqual(self.execute(jobs[0], code=17), [])

    def test_wrong_working_directory_fails(self):
        self.assertEqual(self.execute(next(iter(EXPECTED)),cwd=self.temp,code=1),[])

if __name__ == '__main__':
    unittest.main()
