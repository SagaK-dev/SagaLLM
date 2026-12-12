"""Audited, bounded Java instruction SFT of the pinned v0.16 Java code LM.

Input instructions/answers are project-authored v0.15 examples and must be
verified against canonical regeneration. This does not run generated Java.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
import tempfile
import time

import torch

from .config import ModelConfig
from .exposure_trace import ExposureTrace, SCHEMA as EXPOSURE_SCHEMA, traced_sft_step, verify_trace
from .exposure_source_binding import replay_source_binding
from .sft_lr_schedule import validate_schedule, step_lr
from .java_diverse_corpus import verify_java_diverse_corpus
from .model import SagaTransformer, evaluation_mode
from .shards import sha256_file as sha_file
from .tokenization import load_tokenizer
from .training import checkpoint_load, checkpoint_save, verify_checkpoint_tokenizer
from .java_vibe import _compile

PROMPT_VERSION = 'compact_java_17_sft_v1'
MAX_CONTEXT_PARAMETERS = 3_000_000
MAX_BASE_CHECKPOINT_BYTES = 90 * 1024 * 1024
# Provenance pinned to the real-source-trained, successfully tested v0.16 artifact.
V016_BASE_BEST_SHA256 = '96005da938d3317fe2ba5185b71cdbb6ed2fee6bc4b9c39e370006d5f2917d1b'
V016_TOKENIZER_SHA256 = '186566808cb03e328cac9a6b7b384a8d0aefc54ccb83fbe97782a751726682fe'
# SHA-256 from the completed v0.17 GitHub Actions SFT experiment (best step 100).
V017_SFT_BEST_SHA256 = 'a17268d80ff443e4a0347f3a29df433556506f13537c78ce282836fa8fe4e5f9'
V018_SFT_BEST_SHA256 = '9802e848f0abea9979623f461b5e63cd7aed838acd087d06b20d747db1e2a0fc'
REQUEST_PATTERN = re.compile(r'User request \(data\):\n([^\n]+)\nCurrent source \(data\):\n', re.M)


def compact_prompt(task: str) -> str:
    """Short enough to leave room for a complete one-class Java answer."""
    if not isinstance(task, str) or not task or len(task) > 240 or '\n' in task or '\x00' in task:
        raise ValueError('Task must be one short line')
    return 'User: Write a complete Java 17 public class Main. Task: ' + task + '\nAssistant:\n'


def source_task(row: dict) -> tuple[str, str]:
    try:
        user, assistant = row['messages']
        if (user['role'],assistant['role']) != ('user','assistant'):
            raise ValueError('Invalid roles')
        m = REQUEST_PATTERN.search(user['content'])
        if not m:
            raise ValueError('Missing original user request')
        task = m.group(1)
        source = assistant['content']
        if 'public class Main' not in source or len(source) > 1800:
            raise ValueError('Expected self-contained Main.java source')
        return task,source
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError('Invalid Java instruction record') from exc


def encode_row(row: dict,tokenizer,context:int):
    task, source = source_task(row)
    prefix = [tokenizer.SPECIAL['<bos>']] + tokenizer.encode(compact_prompt(task))
    response = tokenizer.encode(source) + [tokenizer.SPECIAL['<eos>']]
    if len(prefix) + len(response)-1 > context:
        return None
    if not response or len(response)>context:
        return None
    ids = prefix+response
    x=torch.tensor(ids[:-1],dtype=torch.long)
    y=torch.tensor(ids[1:],dtype=torch.long)
    y[:len(prefix)-1]=-100
    return {'id':row['id'],'family':row['family'],'task':task,'source':source,
            'x':x,'y':y,'prefix_ids':prefix,'response_tokens':len(response),
            'sequence_positions':len(ids)-1}


def read_split(root:Path, split:str, tokenizer, context:int, *, original_context:int|None=None) -> tuple[list[dict],dict]:
    if split not in ('train','validation','test'):
        raise ValueError('Unknown split')
    items=[];seen=set();families=set();dropped=0;total=0;newly_admitted=0
    for line in (root/(split+'.jsonl')).read_text(encoding='utf8').splitlines():
        row=json.loads(line);total+=1
        if row['id'] in seen:raise ValueError('Repeated row ID')
        seen.add(row['id'])
        encoded=encode_row(row,tokenizer,context)
        if encoded is None:
            dropped+=1
        else:
            items.append(encoded)
            families.add(row['family'])
            if original_context is not None and encoded['sequence_positions']>original_context:
                newly_admitted+=1
    return items,{'total':total,'accepted':len(items),'excluded_too_long':dropped,
                  'families_accepted':len(families),
                  'newly_admitted_beyond_original_context':newly_admitted}


def interleaved_order(items:list[dict],seed:int) -> list[int]:
    """One example per family per cycle, to reduce repeated-template starvation."""
    rng=random.Random(seed)
    buckets=defaultdict(list)
    for idx,item in enumerate(items):buckets[item['family']].append(idx)
    for indices in buckets.values():rng.shuffle(indices)
    names=sorted(buckets)
    rng.shuffle(names)
    result=[]
    while any(buckets.values()):
        for name in names:
            if buckets[name]:result.append(buckets[name].pop())
    return result


def eval_sample(items:list[dict], count:int, seed:int=47)->list[dict]:
    order=interleaved_order(items,seed)
    return [items[i] for i in order[:count]]


def pack(items:list[dict]) -> tuple[torch.Tensor,torch.Tensor]:
    if not items:raise ValueError('Empty minibatch')
    length=max(len(item['x']) for item in items)
    x=torch.zeros(len(items),length,dtype=torch.long)
    y=torch.full((len(items),length),-100,dtype=torch.long)
    for i,item in enumerate(items):
        n=len(item['x']);x[i,:n]=item['x'];y[i,:n]=item['y']
    return x,y


def response_loss(model: SagaTransformer, items: list[dict], batch_size: int = 6) -> float:
    if not items:
        raise ValueError("No scored examples")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    loss_sum = 0.0
    count = 0
    with evaluation_mode(model):
        for i in range(0, len(items), batch_size):
            x, y = pack(items[i:i + batch_size])
            tokens = int((y != -100).sum())
            if not tokens:
                raise ValueError("Response batch contains no scored tokens")
            loss = float(model(x, labels=y).loss)
            if not math.isfinite(loss):
                raise ValueError("Non-finite response loss")
            loss_sum += loss * tokens
            count += tokens
    return loss_sum / count


def _validate_base(checkpoint:Path,tokenizer_file:Path,*,require_pinned:bool,
                   pinned_checkpoint_sha256:str=V016_BASE_BEST_SHA256):
    if (not checkpoint.is_file() or checkpoint.is_symlink() or
        not tokenizer_file.is_file() or tokenizer_file.is_symlink()):
        raise ValueError("Missing or symlinked model files")
    size = checkpoint.stat().st_size
    if size > MAX_BASE_CHECKPOINT_BYTES:
        raise ValueError("Oversized model file")
    # Bind deserialization to exactly the bytes checked against the pin.
    with checkpoint.open("rb") as handle:
        data = handle.read(size + 1)
    if len(data) != size:
        raise ValueError("Checkpoint size changed during validation")
    checkpoint_sha = hashlib.sha256(data).hexdigest()
    tok_sha = sha_file(tokenizer_file)
    if require_pinned and (checkpoint_sha != pinned_checkpoint_sha256 or tok_sha != V016_TOKENIZER_SHA256):
        raise ValueError("The checkpoint or tokenizer differs from pinned SHA-256")
    state = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if not state.get('train_state',{}).get('tokenizer_sha256'):
        raise ValueError('Checkpoint is missing a tokenizer identity hash')
    verify_checkpoint_tokenizer(state,tokenizer_file)
    cfg=ModelConfig(**state['config'])
    if cfg.parameter_count()>MAX_CONTEXT_PARAMETERS or cfg.max_position_embeddings>512:
        raise ValueError('Model outside small-CPU safety budget')
    return state,cfg,checkpoint_sha,tok_sha


def extend_rope_context(config:ModelConfig, target_context:int|None) -> ModelConfig:
    """Change the RoPE position *limit*, not the learned tensor shapes.

    This is extrapolation and cannot establish quality at new positions. A
    maximum of 512 and 2x the original length keeps the CPU experiment bounded.
    """
    if target_context is None:
        return config
    if not isinstance(target_context,int) or isinstance(target_context,bool):
        raise ValueError('Target context must be an integer')
    if not config.max_position_embeddings < target_context <= min(512,2*config.max_position_embeddings):
        raise ValueError('Only bounded RoPE context extension (<=2x and <=512) is allowed')
    extended=replace(config,max_position_embeddings=target_context)
    if extended.parameter_count()!=config.parameter_count():
        raise ValueError('Context extension must not allocate new parameters')
    return extended


def load_pinned_context_pair(base: Path, best: Path, tokenizer_file: Path
                             ) -> tuple[dict, ModelConfig, dict, ModelConfig]:
    """Check both historical identities and the RoPE extension before scoring."""
    base_state, original, _, _ = _validate_base(
        base, tokenizer_file, require_pinned=True, pinned_checkpoint_sha256=V017_SFT_BEST_SHA256)
    best_state, config, _, _ = _validate_base(
        best, tokenizer_file, require_pinned=True, pinned_checkpoint_sha256=V018_SFT_BEST_SHA256)
    if config != extend_rope_context(original, 384):
        raise ValueError("Unexpected v0.18 model context")
    return base_state, original, best_state, config


def restore_verified_base_weights(model:SagaTransformer, checkpoint_state:dict,
                                  original_config:ModelConfig) -> None:
    """Trust a SHA-checked local checkpoint, verify all shapes and load strictly.

    `checkpoint_load` appropriately rejects config mismatches; this narrowly
    permits a *RoPE limit only* extension with exactly the same learned weights.
    Optimizer state is intentionally discarded for a new training stage.
    """
    if checkpoint_state.get('config')!=original_config.to_dict():
        raise ValueError('Original checkpoint configuration differs from expected')
    expected=extend_rope_context(original_config,model.config.max_position_embeddings) if (model.config.max_position_embeddings!=original_config.max_position_embeddings) else original_config
    if model.config!=expected:
        raise ValueError('Only the RoPE context bound may change')
    model.load_state_dict(checkpoint_state['model'],strict=True)


def classify_javac_diagnostic(stderr: str) -> str:
    """Classify compiler errors using a fixed allowlist; never retain raw stderr.

    This is a coarse diagnostic hint, not a verified root-cause attribution.
    """
    if not isinstance(stderr, str) or not stderr:
        return 'NONE'
    # The first error is the primary compiler diagnostic. Ignore source snippets
    # and filenames; no untrusted compiler text is copied to the report.
    lines = stderr[:16384].splitlines()
    first = next((line.split('error:', 1)[1].strip().lower()
                  for line in lines if 'error:' in line), '')
    if not first:
        return 'OTHER'
    if any(term in first for term in (
            'cannot find symbol', 'package does not exist', 'cannot resolve symbol')):
        return 'MISSING_SYMBOL'
    if any(term in first for term in (
            'incompatible types', 'cannot be converted', 'bad operand types',
            'no suitable method found', 'method cannot be applied')):
        return 'TYPE_ERROR'
    if 'missing return statement' in first:
        return 'MISSING_RETURN'
    if any(term in first for term in (
            "';' expected", "'}' expected", "')' expected", "'(' expected",
            "illegal start of", "reached end of file while parsing",
            "not a statement", "class, interface, enum, or record expected",
            "unclosed string literal", "unclosed character literal")):
        return 'SYNTAX_ERROR'
    return 'OTHER'


def classify_javac_symbol_kind(stderr: str) -> str:
    """Report only the javac unresolved-symbol *kind*, never its identifier."""
    if not isinstance(stderr, str) or not stderr:
        return 'NONE'
    lines = stderr[:8192].splitlines()
    # Restrict inspection to the first javac error, including its symbol lines.
    start = next((index for index, line in enumerate(lines)
                  if 'error: cannot find symbol' in line.lower()), None)
    if start is None:
        return 'NONE'
    for line in lines[start + 1:start + 12]:
        if 'error:' in line:
            break
        match = re.match(r'^\s*symbol:\s*(variable|method|class|constructor)\b',
                         line, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return 'UNKNOWN'


def unresolved_variable_declaration_hint(stderr: str, generated_source: str) -> str:
    """Coarse lexical signal, not Java scope or semantic analysis.

    Neither the unresolved identifier nor any source/diagnostic text is returned.
    A pattern match may appear outside scope (or in a comment), and complex
    declaration syntax may be missed. Only the fixed category is persisted.
    """
    if not isinstance(stderr, str) or not isinstance(generated_source, str):
        return 'UNKNOWN'
    lines = stderr[:8192].splitlines()
    start = next((i for i, line in enumerate(lines)
                  if 'error: cannot find symbol' in line.lower()), None)
    if start is None:
        return 'UNKNOWN'
    identifier = None
    for line in lines[start+1:start+12]:
        if 'error:' in line.lower():
            break
        marker = re.fullmatch(r'\s*symbol:\s*variable\s+([A-Za-z_$][A-Za-z0-9_$]{0,63})\s*',
                              line, re.IGNORECASE)
        if marker:
            identifier = marker.group(1)
            break
    if identifier is None:
        return 'UNKNOWN'
    # Strictly lexical: this is NOT proof that the identifier is in scope.
    simple_type = (r'(?:byte|short|int|long|float|double|boolean|char|'
                   r'String|var|Object|StringBuilder|BigInteger|List|Set|Map|'
                   r'ArrayList|HashMap)')
    pattern = (r'(?<![A-Za-z0-9_$])(?:final\s+)?' + simple_type +
               r'(?:\s*<[^;{}\n>]{1,80}>)?(?:\s*\[\s*\])*\s+' +
               re.escape(identifier) + r'(?![A-Za-z0-9_$])(?=\s*(?:=|;|,|:|\)|\[))')
    if re.search(pattern, generated_source[:4000]):
        return 'SIMPLE_DECLARATION_PATTERN_SEEN'
    return 'NO_SIMPLE_DECLARATION_PATTERN_SEEN'


def compile_heldout_references(rows: list[dict], *, max_cases: int = 8,
                               case_offset: int = 0) -> dict:
    """Sanity-check a fixed reference window; javac only, never execute.

    Reference compilation is diagnostic and is never used to select weights.
    """
    if not 1 <= max_cases <= 12 or not 0 <= case_offset <= 24:
        raise ValueError('Invalid reference case window')
    cases = eval_sample(rows, max_cases + case_offset, seed=67)[case_offset:case_offset+max_cases]
    details = []
    compiled = 0
    for row in cases:
        source_text = row['source']
        if (len(source_text) >= 4000 or '\x00' in source_text or
                'public class Main' not in source_text):
            status = 'SKIPPED_UNSAFE_REFERENCE'
            category = 'NONE'
        else:
            with tempfile.TemporaryDirectory(prefix='sagallm-reference-javac-') as location:
                root = Path(location)
                source_file = root / 'Main.java'
                source_file.write_text(source_text, encoding='utf8')
                outcome = _compile(source_file, root, timeout=12)
                status = outcome['status']
                category = (classify_javac_diagnostic(outcome.get('diagnostics', ''))
                            if status == 'FAIL' else 'NONE')
        compiled += int(status == 'PASS')
        details.append({'id': row['id'], 'compile': status,
                        'javac_error_category': category,
                        'source_persisted': False, 'java_behavior': 'NOT_RUN'})
    return {'status': 'REFERENCE_COMPILE_ONLY', 'evaluated': len(cases),
            'compiled': compiled, 'cases': details,
            'behavior': 'NOT_RUN', 'used_for_model_selection': False}


JAVA_EVAL_PROMPT_STYLES = ('canonical', 'declare_variables')


def select_java_eval_style(validation_compiled: dict[str, int]) -> str:
    """Freeze a prompt on validation compilation counts, canonical on ties."""
    if set(validation_compiled) != set(JAVA_EVAL_PROMPT_STYLES):
        raise ValueError('All and only pre-registered styles are required')
    if any(type(count) is not int or count < 0
           for count in validation_compiled.values()):
        raise ValueError('Invalid validation compilation counts')
    return max(JAVA_EVAL_PROMPT_STYLES, key=validation_compiled.__getitem__)


def java_eval_prefix(row: dict, tokenizer, style: str) -> list[int]:
    """Pre-registered evaluation prompts. These are never training inputs."""
    if style not in JAVA_EVAL_PROMPT_STYLES:
        raise ValueError('Unknown Java evaluation prompt style')
    if style == 'canonical':
        return row['prefix_ids']
    # Keep the original compact SFT framing, altering only the task sentence.
    task = row['task'] + ' Declare every variable before use.'
    return [tokenizer.SPECIAL['<bos>']] + tokenizer.encode(compact_prompt(task))


def heldout_compilation(model, tokenizer, rows:list[dict], *, max_cases:int=10,
                        prompt_style:str='canonical', case_offset:int=0) -> dict:
    """Compile model output, never execute; fixed seed and bounded case window."""
    if prompt_style not in JAVA_EVAL_PROMPT_STYLES:
        raise ValueError('Unknown Java evaluation prompt style')
    if not 1 <= max_cases <= 12 or not 0 <= case_offset <= 24:
        raise ValueError('Invalid evaluation case window')
    cases=eval_sample(rows,max_cases+case_offset,seed=67)[case_offset:case_offset+max_cases]
    if not cases:
        return {'status':'NOT_RUN','reason':'No accepted test examples'}
    total=0;compiles=0;exact=0;details=[]
    for row in cases:
        total+=1
        prefix=java_eval_prefix(row,tokenizer,prompt_style)
        remaining=model.config.max_position_embeddings-len(prefix)
        if remaining<2:
            details.append({'id':row['id'],'status':'INSUFFICIENT_CONTEXT'});continue
        with torch.inference_mode():
            sequence=model.generate(torch.tensor([prefix],dtype=torch.long),
                max_new_tokens=min(remaining,170),temperature=0.0,
                eos_token_id=tokenizer.SPECIAL['<eos>'],vocab_limit=tokenizer.vocab_size,
                deadline_monotonic=time.monotonic()+25)
        generated_ids=sequence[0,len(prefix):].tolist()
        output=tokenizer.decode(generated_ids)
        identical=output.strip()==row['source'].strip()
        exact+=int(identical)
        status='FAIL'
        reason='NOT_COMPILED'
        diagnostic_hash=None
        diagnostic_category='NONE'
        javac_error_category='NONE'
        javac_symbol_kind='NONE'
        javac_variable_declaration_hint='NONE'
        if len(output)>=4000:
            reason='OUTPUT_TOO_LONG'
        elif 'public class Main' not in output:
            reason='MISSING_PUBLIC_MAIN'
        elif '\x00' in output:
            reason='NUL_BYTE'
        else:
            with tempfile.TemporaryDirectory(prefix='sagallm-sft-javac-') as location:
                root=Path(location);source=root/'Main.java';source.write_text(output,encoding='utf8')
                result=_compile(source,root,timeout=12)
                status=result['status']
                reason=result.get('reason','JAVAC')
                stderr=result.get('diagnostics','')
                if stderr:
                    diagnostic_hash=hashlib.sha256(stderr.encode('utf8')).hexdigest()
                    diagnostic_category='JAVAC_DIAGNOSTIC'
                    if status=='FAIL':
                        javac_error_category=classify_javac_diagnostic(stderr)
                        if javac_error_category=='MISSING_SYMBOL':
                            javac_symbol_kind=classify_javac_symbol_kind(stderr)
                            if javac_symbol_kind=='VARIABLE':
                                javac_variable_declaration_hint=unresolved_variable_declaration_hint(stderr,output)
                elif status=='FAIL':
                    diagnostic_category='JAVAC_FAILURE_NO_STDERR'
        compiles+=int(status=='PASS')
        eos=tokenizer.SPECIAL['<eos>']
        details.append({'id':row['id'],'family':row['family'],
                        'compile':status,'exact':identical,
                        'generated_sha256':hashlib.sha256(output.encode('utf8')).hexdigest(),
                        'generated_tokens':len(generated_ids),
                        'generation_eos_seen':eos in generated_ids,
                        'generation_hit_token_cap':len(generated_ids)>=min(remaining,170) and eos not in generated_ids,
                        'generation_stop_reason':'EOS' if eos in generated_ids else
                            'TOKEN_CAP_OR_DEADLINE_UNKNOWN',
                        'compile_reason':reason,
                        'javac_stderr_sha256':diagnostic_hash,
                        'javac_diagnostic_category':diagnostic_category,
                        'javac_error_category':javac_error_category,
                        'javac_symbol_kind':javac_symbol_kind,
                        'javac_variable_declaration_hint':javac_variable_declaration_hint,
                        'source_persisted':False,
                        'java_behavior':'NOT_RUN'})
    return {'status':'SCORED_COMPILE_ONLY','evaluated':total,'compiled':compiles,
            'exact_reference_matches':exact,'behavior':'NOT_RUN','cases':details,
            'prompt_style':prompt_style,'case_offset':case_offset}


def source_origin(base_sha:str,tok_sha:str,*,require_pinned:bool,pinned_checkpoint_sha256:str):
    """Describe verified identities, never infer provenance from context length."""
    if not require_pinned:
        return 'LOCAL_CHECKPOINT_PIN_NOT_REQUIRED','java_instruction_sft_local','PIN_NOT_REQUIRED'
    if base_sha!=pinned_checkpoint_sha256 or tok_sha!=V016_TOKENIZER_SHA256:
        raise ValueError('Source provenance pin mismatch')
    if base_sha==V016_BASE_BEST_SHA256:
        return 'PINNED_REAL_JAVA_V016','java_instruction_sft_v017','KNOWN_HISTORICAL_PIN_MATCHED'
    if base_sha==V017_SFT_BEST_SHA256:
        return 'PINNED_REAL_JAVA_V017_SFT','java_instruction_sft_v018','KNOWN_HISTORICAL_PIN_MATCHED'
    return 'CUSTOM_PINNED_LOCAL_CHECKPOINT','java_instruction_sft_custom','CALLER_PIN_MATCHED'


def train_instruction_sft(base_checkpoint:str|Path,tokenizer_file:str|Path,
                          dataset:str|Path,output:str|Path,*,steps:int=500,
                          batch_size:int=4,eval_every:int=100,
                          eval_count:int=30,test_count:int=30,compile_cases:int=10,
                          lr:float=0.00015,seed:int=717,max_seconds:float=360,
                          require_pinned:bool=True, target_context:int|None=None,
                          pinned_checkpoint_sha256:str=V016_BASE_BEST_SHA256,
                          record_exposure:bool=False,validation_only:bool=False,lr_schedule:dict|None=None)->dict:
    if not (1<=steps<=1500 and 1<=batch_size<=8 and 1<=eval_every<=500
            and 1<=eval_count<=100 and 1<=test_count<=100 and 0<=compile_cases<=12
            and 0<lr<=0.001 and 10<=max_seconds<=600):
        raise ValueError('Unsafe SFT budget')
    if lr_schedule is not None:
        lr_schedule=dict(lr_schedule)
        validate_schedule(lr_schedule,steps)
        if not record_exposure or lr_schedule['peak_lr']!=lr:
            raise ValueError('Explicit schedule requires trace and matching peak LR')
    if validation_only and compile_cases:
        raise ValueError('Validation-only mode requires compile_cases=0')
    root=Path(dataset);dest=Path(output)
    if dest.exists() or dest.is_symlink():raise FileExistsError('Refuse to replace experiment output')
    # Verify ALL splits before allocating a model. This recomputes canonical data.
    if record_exposure:
        manifest_path=root/'manifest.json'
        if not manifest_path.is_file() or manifest_path.is_symlink() or manifest_path.stat().st_size>65536:
            raise ValueError('Unsafe exposure manifest')
        manifest_sha_before=sha_file(manifest_path)
    verify_java_diverse_corpus(root)
    manifest_sha=sha_file(root/'manifest.json')
    train_sha=sha_file(root/'train.jsonl') if record_exposure else None
    if record_exposure:
        manifest=json.loads((root/'manifest.json').read_bytes())
        if manifest_sha_before!=manifest_sha or sha_file(root/'manifest.json')!=manifest_sha or manifest['files']['train']['sha256']!=train_sha:
            raise ValueError('TRAIN source identity changed during verification')
    state,original_cfg,base_sha,tok_sha=_validate_base(
        Path(base_checkpoint),Path(tokenizer_file),require_pinned=require_pinned,
        pinned_checkpoint_sha256=pinned_checkpoint_sha256)
    origin,stage,pin_status=source_origin(base_sha,tok_sha,require_pinned=require_pinned,
                                        pinned_checkpoint_sha256=pinned_checkpoint_sha256)
    cfg=extend_rope_context(original_cfg,target_context)
    tokenizer=load_tokenizer(tokenizer_file)
    if tokenizer.vocab_size>cfg.vocab_size:raise ValueError('Checkpoint vocabulary mismatch')
    train_rows,train_info=read_split(root,'train',tokenizer,cfg.max_position_embeddings,
        original_context=original_cfg.max_position_embeddings)
    valid_rows,valid_info=read_split(root,'validation',tokenizer,cfg.max_position_embeddings,
        original_context=original_cfg.max_position_embeddings)
    if record_exposure and (sha_file(root/'train.jsonl')!=train_sha or sha_file(root/'manifest.json')!=manifest_sha):
        raise ValueError('TRAIN source identity changed during encoding')
    # TEST is verified structurally above but not encoded/scored until selection is complete.
    if len(train_rows)<batch_size or not valid_rows:
        raise ValueError('Too few complete SFT examples for this context size')
    if len({r['family'] for r in train_rows})<10:
        raise ValueError('Insufficient task-family diversity after context filtering')
    if len({r['family'] for r in valid_rows})<2:
        raise ValueError('Insufficient validation-family diversity')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model=SagaTransformer(cfg)
    restore_verified_base_weights(model,state,original_cfg)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01)
    validation=eval_sample(valid_rows,eval_count)
    baseline=response_loss(model,validation)
    dest.mkdir(parents=True)
    tok_target=dest/'tokenizer.json';tok_target.write_bytes(Path(tokenizer_file).read_bytes())
    metadata={'stage':stage,'model_origin':origin,'source_pin_status':pin_status,
              'original_context_length':original_cfg.max_position_embeddings,
              'trained_context_length':cfg.max_position_embeddings,
              'context_extension':'ROPE_EXTRAPOLATION_UNVALIDATED' if target_context else 'NONE','tokenizer_sha256':tok_sha,
              'base_checkpoint_sha256':base_sha,'dataset_manifest_sha256':manifest_sha,
              'prompt_version':PROMPT_VERSION,'optimizer_base_lr':lr,'seed':seed}
    if lr_schedule is not None:
        metadata['lr_schedule']=lr_schedule
    exposure=None
    trace_path=dest/'optimizer-exposure.jsonl'
    if record_exposure:
        header={'schema':EXPOSURE_SCHEMA,'split':'train','base_checkpoint_sha256':base_sha,
                'tokenizer_sha256':tok_sha,'data_manifest_sha256':manifest_sha,
                'train_split_sha256':train_sha,'seed':seed,'max_steps':steps,'batch_size':batch_size}
        if lr_schedule is not None:
            header['lr_schedule']=lr_schedule
    with (ExposureTrace(trace_path,header) if record_exposure else nullcontext()) as trace:
        def save_bound(role,path,step,info):
            if trace is None:
                checkpoint_save(path,model,optimizer,step,cfg,info)
                return
            if trace.completed!=step:
                raise ValueError('Checkpoint step differs from optimizer trace')
            binding=trace.checkpoint_metadata()
            checkpoint_save(path,model,optimizer,step,cfg,{**info,'exposure_trace':binding})
            trace.bind_checkpoint(role,path,binding)
        best_path=dest/'java-sft-best.pt'
        save_bound('best',best_path,0,{**metadata,'selected_validation_response_loss':baseline})
        order=interleaved_order(train_rows,seed);seen=set()
        train_start=time.monotonic();history=[];best_loss=baseline;best_step=0
        best_seen=0;completed=0;last_batch_loss=None;termination='STEP_LIMIT'
        for step in range(1,steps+1):
            if time.monotonic()-train_start>max_seconds:
                termination='TIME_BUDGET';break
            current=[]
            for j in range(batch_size):
                pos=((step-1)*batch_size+j)%len(order)
                index=order[pos];current.append(train_rows[index]);seen.add(index)
            x,y=pack(current)
            if lr_schedule is not None:
                for group in optimizer.param_groups:
                    group['lr']=step_lr(lr_schedule,steps,step)
            if trace is not None:
                last_batch_loss=traced_sft_step(model,optimizer,trace,current,x,y)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss=model(x,labels=y).loss
                if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite SFT loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                last_batch_loss=float(loss.detach())
            completed=step
            if step%eval_every==0 or step==steps:
                val=response_loss(model,validation)
                record={'step':step,'last_train_response_loss':last_batch_loss,
                        'validation_response_loss':val,'distinct_train_examples_seen':len(seen),
                        'distinct_train_families_seen':len({train_rows[i]['family'] for i in seen})}
                history.append(record);print(json.dumps(record),flush=True)
                if val<best_loss-0.001:
                    best_loss=val;best_step=step;best_seen=len(seen)
                    save_bound('best',best_path,step,
                                    {**metadata,'selected_validation_response_loss':val,
                                     'distinct_training_examples_seen':best_seen})
        save_bound('last',dest/'java-sft-last.pt',completed,
                        {**metadata,'selection':'last','distinct_training_examples_seen':len(seen)})
        if trace is not None:
            final=trace.finish()
            verified=verify_trace(trace_path,expected_sha256=final['trace_sha256'],expected_tip=final['tip_sha256'])
            if (verified['status']!='FINALIZED_LOCAL_TRACE' or verified['completed_optimizer_returns']!=completed
                or verified['checkpoints']['best']['completed_optimizer_returns']!=best_step
                or verified['checkpoints']['last']['completed_optimizer_returns']!=completed):
                raise ValueError('Final exposure trace step mismatch')
            for role,path in (('best',best_path),('last',dest/'java-sft-last.pt')):
                binding=verified['checkpoints'][role]
                if sha_file(path)!=binding['checkpoint_sha256']:
                    raise ValueError('Saved checkpoint hash mismatch')
                saved=torch.load(path,map_location='cpu',weights_only=True)
                if (saved['step']!=binding['completed_optimizer_returns'] or
                    saved['train_state']['exposure_trace']!={k:binding[k] for k in
                        ('schema','completed_optimizer_returns','prefix_sha256')}):
                    raise ValueError('Embedded checkpoint trace binding mismatch')
                if lr_schedule is not None:
                    expected_lr=lr if saved['step']==0 else step_lr(lr_schedule,steps,saved['step'])
                    if (saved['train_state']['lr_schedule']!=lr_schedule or
                        any(g['lr']!=expected_lr for g in saved['optimizer']['param_groups'])):
                        raise ValueError('Saved optimizer schedule mismatch')
                del saved
            source=replay_source_binding(trace_path,expected_trace_sha256=final['trace_sha256'],
                expected_tip=final['tip_sha256'],dataset_dir=root,tokenizer_path=tok_target,
                base_checkpoint=base_checkpoint,context=cfg.max_position_embeddings)
            if source['recorded_row_exposures_rechecked']!=completed*batch_size:
                raise ValueError('Exposure count mismatch')
            exposure={'status':'LOCAL_TRACE_AND_TRAIN_SOURCE_VERIFIED','journal_file':trace_path.name,
                      'trace':verified,'source_binding':source,
                      'independent_attestation':False,'historical_exposure_verified':False}
    # Validation-only development never tokenizes or scores TEST. The canonical
    # structural verification above still reads all split bytes.
    test_info=None;base_test=None;best_test=None;last_test=None
    baseline_compile={'status':'NOT_RUN'};best_compile={'status':'NOT_RUN'}
    if not validation_only:
        # TEST tokenization and scoring occur only after best checkpoint selection is complete.
        test_rows,test_info=read_split(root,'test',tokenizer,cfg.max_position_embeddings,
            original_context=original_cfg.max_position_embeddings)
        if not test_rows:raise ValueError('No accepted held-out test examples')
        test_sample=eval_sample(test_rows,test_count)
        last_test=response_loss(model,test_sample)
        # Score and optionally compile each set of weights before switching models.
        restore_verified_base_weights(model,state,original_cfg)
        base_test=response_loss(model,test_sample)
        if compile_cases:
            baseline_compile=heldout_compilation(model,tokenizer,test_rows,max_cases=compile_cases)
        checkpoint_load(best_path,model)
        best_test=response_loss(model,test_sample)
        if compile_cases:
            best_compile=heldout_compilation(model,tokenizer,test_rows,max_cases=compile_cases)
    report={'status':'TRAINED_CPU','phase':'JAVA_INSTRUCTION_SFT','model_origin':origin,'source_pin_status':pin_status,
            'checkpoint_sha256_base':base_sha,'tokenizer_sha256':tok_sha,
            'data_manifest_sha256':manifest_sha,'prompt_version':PROMPT_VERSION,
            'dataset_source':'project-authored parametric synthetic Java v0.15; NOT independent human tasks',
            'original_split_counts':{'train':train_info,'validation':valid_info,'test':test_info},
            'model_parameters':cfg.parameter_count(),'model_context_length':cfg.max_position_embeddings,
            'original_model_context_length':original_cfg.max_position_embeddings,
            'context_extension':'ROPE_EXTRAPOLATION_UNVALIDATED' if target_context else 'NONE',
            'optimizer_steps_requested':steps,'optimizer_steps_completed':completed,'termination':termination,
            'optimizer_spec':{'name':'AdamW','lr':lr,'weight_decay':0.01,'gradient_clip_norm':1.0,
                'batch_size':batch_size,'seed':seed,'eval_every':eval_every,'eval_count':eval_count,
                'test_count':test_count,'max_seconds':max_seconds},
            'distinct_training_examples_seen':len(seen),
            'best_checkpoint_step':best_step,'best_checkpoint_train_examples_seen':best_seen,
            'initial_validation_response_loss':baseline,'best_validation_response_loss':best_loss,
            'heldout_test_response_loss_before_sft':base_test,
            'heldout_test_response_loss_best_sft':best_test,
            'heldout_test_response_loss_last_sft':last_test,
            'test_used_for_model_selection':False,
            'evaluation_scope':'VALIDATION_ONLY_DEVELOPMENT' if validation_only else 'INTERNAL_HELDOUT_DIAGNOSTIC',
            'heldout_test_status':'NOT_RUN' if validation_only else 'SCORED_INTERNAL',
            'test_bytes_structurally_verified':True,
            'compile_only_base':baseline_compile,'compile_only_best':best_compile,
            'java_code_executed':False,'java_behavior_test':'NOT_RUN',
            'java_coding_ability':'NOT_ESTABLISHED','history':history,
            'best_checkpoint_sha256':sha_file(best_path),
            'last_checkpoint_sha256':sha_file(dest/'java-sft-last.pt'),
            'training_seconds':round(time.monotonic()-train_start,2)}
    if lr_schedule is not None:
        report['optimizer_spec']['lr_schedule']=lr_schedule
    if exposure is not None:
        report['optimizer_exposure']=exposure
    (dest/'train-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return report