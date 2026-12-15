import ast,copy,importlib.util,sys
import torch

def load(path,name):
    module_name='sparse_direct_'+path.parent.name+'_'+path.stem
    spec=importlib.util.spec_from_file_location(module_name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[module_name]=mod
    spec.loader.exec_module(mod)
    return getattr(mod,name)

def statements(code):return ast.parse(code).body

def transform(src,t,args,stage):
    tree=ast.parse(src)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==t.fn.__name__)
    decorator=next(n for n in main.decorator_list if isinstance(n,ast.Call))
    meta=next(k.value for k in decorator.keywords if k.arg=='triton_meta')
    def sub(d,key):
        return next(v for k,v in zip(d.keys,d.values) if k.value==key)
    def put(d,k,v):
        for i,key in enumerate(d.keys):
            if key.value==k:d.values[i]=ast.Constant(v);return
        d.keys.append(ast.Constant(k));d.values.append(ast.Constant(v))
    opts=sub(meta,'npu_compile_options')
    extra=()
    put(opts,'enable_dynamic_cv_pipeline',True)
    names=t.fn.arg_names
    def counts(name):
        x=args[names.index(name)].detach().int().cpu()
        return x.flatten().tolist()
    if stage=='dkdv':
        outer=next(n for n in main.body if isinstance(n,ast.For) and n.target.id=='task_id')
        group=next(n for n in outer.body if isinstance(n,ast.For) and n.target.id=='off_g')
        partial=next(n for n in group.body if isinstance(n,ast.For))
        full_if=next(n for n in group.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='HAS_FULL_BLOCKS')
        full=next(n for n in full_if.body if isinstance(n,ast.For))
        consts={n.target.id:n.value.value for n in main.body if isinstance(n,ast.AnnAssign) and isinstance(n.value,ast.Constant)}
        q=args[names.index('arg_Q')];k=args[names.index('arg_K')]
        qlen=q.shape[2];kvlen=k.shape[2]
        blockm=consts['BLOCK_M1'];blockn=consts['BLOCK_N1']
        mq=consts['SPARSE_Q_BLOCK_SIZE']//blockm;nk=(kvlen+blockn-1)//blockn
        pk=counts('arg_Q_NUM_BLKS')
        fk=counts('arg_FULL_Q_NUM_BLKS') if consts['HAS_FULL_BLOCKS'] else [0]*len(pk)
        records=[]; offsets=[];core=int(args[len(names)])
        for pid in range(core):
            offsets.append(len(records))
            for task in range(pid,nk*k.shape[1],core):
                row=(task%nk)//(consts['SPARSE_KV_BLOCK_SIZE']//blockn)
                for g in range(consts['GQA_SHARED_HEADS']):
                    for flag,count in enumerate((pk[row],fk[row])):
                        for pos in range(min(count*mq,(qlen+blockm-1)//blockm)):
                            records.append([task,g,pos,flag])
        offsets.append(len(records))
        extra=tuple(torch.tensor(v,dtype=torch.int32,device=q.device) for v in (records,offsets))
        for new in ('arg_FLAT_DESC','arg_FLAT_OFFSETS'):
            main.args.args.append(ast.arg(arg=new));put(sub(meta,'signature'),new,'*i32')
        loop=statements('for ci in range(tl.load(arg_FLAT_OFFSETS+pid),tl.load(arg_FLAT_OFFSETS+pid+1)):\n    pass')[0]
        loop.body=statements('task_id=tl.load(arg_FLAT_DESC+4*ci)\noff_g=tl.load(arg_FLAT_DESC+4*ci+1)\nstart_m=tl.load(arg_FLAT_DESC+4*ci+2)')
        loop.body+=outer.body[:outer.body.index(group)]
        group_prefix=group.body[:group.body.index(partial)]
        loop.body+=group_prefix
        if consts['HAS_FULL_BLOCKS']:
            branch=statements('if tl.load(arg_FLAT_DESC+4*ci+3)!=0:\n    pass')[0]
            branch.body=full_if.body[:full_if.body.index(full)]+full.body
            branch.orelse=partial.body;loop.body.append(branch)
        else:loop.body+=partial.body
        main.body[main.body.index(outer)]=loop
    else:
        kv=counts('arg_KV_NUM_BLKS')
        fullarg='arg_FULL_KV_NUM_BLKS'
        fk=counts(fullarg) if fullarg in names else []
        for fun in (f for f in tree.body if isinstance(f,ast.FunctionDef)):
            for n in ast.walk(fun):
                if not isinstance(n,ast.For) or not isinstance(n.target,ast.Name) or n.target.id not in ('start_n','kv_work_pos'):continue
                if not isinstance(n.iter,ast.Call):continue
                values=fk if 'full_kv_num_blocks' in ast.unparse(n.iter) else kv
                if stage=='fwd' and fun is main:
                    assignments=[a for a in ast.walk(fun) if isinstance(a,ast.Assign) and a.lineno<n.lineno and any(isinstance(target,ast.Name) and target.id=='kv_num_blocks' for target in a.targets)]
                    if assignments and 'FULL_KV_NUM_BLKS' in ast.unparse(max(assignments,key=lambda a:a.lineno).value):
                        values=fk
                elif stage=='fwd':
                    calls=[c for c in ast.walk(main) if isinstance(c,ast.Call) and isinstance(c.func,ast.Name) and c.func.id==fun.name]
                    tags={v.value.value for c in calls for v in c.keywords if v.arg=='IS_FULL_BLOCKS' and isinstance(v.value,ast.Constant)}
                    values=kv if tags=={False} else fk if tags=={True} else kv+fk
                if values and min(values)==max(values) and values[0] in (0,1):
                    consts={x.target.id:x.value.value for x in main.body if isinstance(x,ast.AnnAssign) and isinstance(x.value,ast.Constant)}
                    tile=consts.get('BLOCK_N',consts.get('BLOCK_N2',128))
                    mult=consts.get('SPARSE_KV_BLOCK_SIZE',128)//tile
                    if 'kv_num_blocks'==ast.unparse(n.iter.args[-1]):mult=1
                    n.iter=ast.parse('tl.static_range(0,'+str(mult*values[0])+')',mode='eval').body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n',extra

