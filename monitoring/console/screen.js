"use strict";

const el = id => document.getElementById(id);
const make = (tag, text = "", cls = "") => {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const set = (id, ...values) => el(id).replaceChildren(...values);
const strong = (text, cls = "") => make("b", text, cls);
const fmt = (n, d = 0) => Number.isFinite(n)
  ? n.toLocaleString("en-US", {minimumFractionDigits:d, maximumFractionDigits:d}) : "—";
const unit = (n, u, digits = 0) => Number.isFinite(n) ? fmt(n,digits)+u : "—";
const pct = (n,d = 1) => unit(n,"%",d);
const rate = n => unit(n," tok/s",1);
const ms = n => unit(n," ms",1);
const sec = n => Number.isFinite(n) ? unit(n/1000," s",3) : "—";
const ratio = (value, capacity) => Number.isFinite(value) && capacity>0 ? 100*value/capacity : null;
const clock = t => new Date(t*1000).toLocaleTimeString("zh-CN",{hour12:false});
const duration = s => {
  if (!Number.isFinite(s)) return "—";
  const part = Math.floor(s/60);
  return (part>=60 ? Math.floor(part/60)+"h " : "") + part%60+"m "+String(Math.floor(s%60)).padStart(2,"0")+"s";
};
let lang = "zh", span = 300, scale = "linear", paused = false, busy = false, snapshot;
const text = (zh,en) => lang==="zh" ? zh : en;
const palette = {green:"#37fa94",cyan:"#17dbff",violet:"#c6a2ff",slate:"#b3bfcc",warn:"#ced4d9",bad:"#ff5a54"};
const enabled = {total:true,decode:true,step:true,gpu:true,cpu:true,vram:false,limits:true};
const numberOrDash = n => Number.isFinite(n) ? n : null;
const valid = values => values.filter(Number.isFinite);
const mean = values => valid(values).reduce((sum,value)=>sum+value,0)/valid(values).length;
const peak = values => valid(values).length ? Math.max(...valid(values)) : null;
const total = values => valid(values).reduce((a,b)=>a+b,0);
const level = (v,warn,bad) => v>=bad ? "bad" : v>=warn ? "warn" : "";

function connection(label,mode) {
  set("connection",label);
  el("connection").dataset.state = mode;
}

function card(title,pairs){
  const panel = make("section","","summary");
  const rows = make("dl");
  for(const [key,value,cls] of pairs){
    const row = make("div");
    row.append(make("dt",key),make("dd",value,cls));
    rows.append(row);
  }
  panel.append(make("h2",title),rows);
  return panel;
}

function paintOverview(data,points) {
  const {plan,traffic:t,hardware:hw} = data;
  const h = hw.samples.at(-1) || {};
  const last = t.last || {};
  const fin = t.samples.at(-1) || {};
  const engine = t.engine || {};
  const latest = points.at(-1);
  const load = ratio(h.vram_used,h.vram_total);
  const ram = h.ram_total-h.ram_available;
  const used = ratio(ram,h.ram_total);
  const disk = ratio(h.disk_used,h.disk_total);
  const fields = [
    ["GPU",h.utilization,85,95],
    ["CPU",h.cpu_pct,80,95],
    [text("显存","VRAM"),load,90,98.5],
    [text("内存","RAM"),used,90,97],
    [text("温度","Temp"),h.temp_c,80,85,"°C"]
  ];
  const alerts = fields.filter(([,v,w])=>v>=w);
  const warning = alerts.some(([,v,,b])=>v>=b) ? "bad" : alerts.length ? "warn" : "";
  const state = t.status || (t.active ? "busy" : "online");
  const phase = {
    online:text("就绪","Ready"), busy:text("推理中","Running"), draining:text("排空中","Draining"),
    reload:text("重载中","Reloading"), clear:text("清理中","Clearing"),
    benchmark:text("基准测试","Benchmark"),failed:text("异常","Failed"),stopping:text("正在停止","Stopping")
  }[state] || text("连接中","Connecting");
  if (!paused) connection(phase,state==="failed"?"offline":state);
  el("alarm").dataset.level = warning;
  const title = warning==="bad" ? text("超过阈值","Limit exceeded") : text("阈值预警","Warning");
  const message = alerts.map(([name,v,,,u])=>name+" "+unit(v,u||"%",1)).join(" · ");
  set("alarm-message",warning ? "[!] "+title+"　"+message :
    h.unavailable ? text("[!] 部分硬件读数暂不可用","[!] Some hardware readings are unavailable") :
    hw.samples.length ? text("[✓] 各项指标均在阈值内","[✓] All readings within limits") : text("[…] 等待硬件读数","[…] Waiting for hardware data"));
  set("limits",text("告警阈值　GPU≥95% · CPU≥95% · 显存≥98.5% · 温度≥85°C",
                    "Limits　GPU≥95% · CPU≥95% · VRAM≥98.5% · Temp≥85°C"));
  const quant = plan.weights || "UD-Q4_K_XL";
  const context = plan.context%1024===0 ? plan.context===1048576?"1M":fmt(plan.context/1024)+"K" : fmt(plan.context);
  const memory = (a,b,percentage) => b>0 ? fmt(a/1024,1)+"/"+fmt(b/1024,1)+" GiB ("+pct(percentage,0)+")" : "—";
  const boot = [unit(t.load_s," s",1),unit(t.warm_s," s",1)].join(" / ");
  const generated = t.tokens;
  const input = t.read;
  const draft = last.offered ? pct(fin.draft)+" ("+fmt(last.accepted)+"/"+fmt(last.offered)+")" : "—";
  const drive = disk!=null ? pct(disk)+" ("+fmt(h.disk_used,0)+"/"+fmt(h.disk_total,1)+" GiB)" : "—";
  const io = Number.isFinite(h.disk_read) ? fmt(h.disk_read,1)+" / "+fmt(h.disk_write,1)+" MiB/s" : "—";
  set("overview",
    card(text("服务状态","Service"),[
      [text("运行状态","State"),phase,"cyan"],
      [text("模型","Model"),"Qwen4-35B-A3B"],
      [text("活跃 / 排队","Active / queued"),fmt(t.active)+" / "+fmt(t.queued)+" ("+plan.concurrency+")"],
      [text("请求统计","Requests"),text(fmt(t.completed)+" 成功 · "+fmt(t.errors)+" 失败 · "+fmt(t.cancelled)+" 取消",fmt(t.completed)+" ok · "+fmt(t.errors)+" failed · "+fmt(t.cancelled)+" cancelled")],
      [text("运行时长","Uptime"),duration(t.uptime_s)],
      [text("上下文窗口","Context"),context],
      [text("量化 / KV","Weights / KV"),quant+" / "+plan.kv],
      [text("加载 / 预热","Load / warmup"),boot]
    ]),
    card(text("吞吐性能","Throughput"),[
      [text("实时速率","Live rate"),rate(latest?.sum),"green"],
      [text("解码速率","Decode rate"),rate(fin.decode)],
      [text("首字延迟","First token"),sec(fin.ttft_ms)],
      [text("首个正文","First text"),sec(fin.body_ms)],
      [text("预填充耗时","Prefill"),ms(last.prefill_ms)],
      [text("草稿采纳率","Draft accepted"),draft],
      [text("累计生成","Generated"),fmt(generated)+" tok"],
      [text("累计总吞吐","Processed"),fmt(generated+input)+" tok"]
    ]),
    card(text("缓存与专家","Cache & experts"),[
      [text("前缀命中率","Prefix hits"),pct(fin.prefix)],
      [text("缓存命中","Cache hits"),unit(last.reused," token")],
      [text("专家命中率","Expert hits"),pct(fin.experts)],
      [text("GPU / CPU 专家","GPU / CPU jobs"),fmt(engine.gpu_experts)+" / "+fmt(engine.cpu_experts)],
      [text("CPU 专家耗时","CPU experts"),ms(engine.cpu_ms)],
      [text("路由 / 搬运等待","Route / copy wait"),Number.isFinite(engine.route_wait_ms) ? fmt(engine.route_wait_ms,1)+" / "+ms(engine.stage_wait_ms) : "—"],
      [text("PCIe 搬运量","PCIe transfer"),unit(engine.htod_bytes/1048576," MiB",1)],
      [text("PLE / KV 后端","PLE / KV"),(plan.ple_direct?"direct":"mmap")+" / "+(plan.kv_blocks?"blk-"+plan.kv_blocks:"VRAM")]
    ]),
    card(text("硬件监控","Hardware"),[
      [text("GPU 占用","GPU load"),pct(h.utilization,0),level(h.utilization,85,95)],
      [text("显存占用","VRAM"),h.vram_total ? fmt(h.vram_used)+"/"+fmt(h.vram_total)+" MiB ("+pct(load)+")":"—",level(load,90,98.5)],
      [text("GPU 温度","GPU temp"),unit(h.temp_c," °C",1),level(h.temp_c,80,85)],
      [text("功耗 / 频率","Power / clock"),unit(h.watts," W",1)+" · "+unit(h.clock_mhz," MHz")],
      [text("CPU 占用","CPU load"),pct(h.cpu_pct),level(h.cpu_pct,80,95)],
      [text("系统内存","RAM"),memory(ram,h.ram_total,used),level(used,90,97)],
      [text("磁盘空间","Disk used"),drive],
      [text("磁盘读写","Disk R/W"),io]
    ])
  );
  set("devices",hw.gpu+"　/　"+hw.cpu+"　/　"+data.model);
  set("updated",text("只读 · 更新于 ","Read only · Updated ")+clock(t.now));
}

function setupControls(){
  const names = {
    total:[text("总吞吐 tok/s","Total tok/s"),"green"],
    decode:[text("解码 tok/s","Decode tok/s"),"cyan"],
    step:[text("单步词元量","Tokens / step"),"bar"],
    gpu:[text("GPU 占用","GPU"),"cyan"],cpu:[text("CPU 占用","CPU"),"violet"],
    vram:[text("显存","VRAM"),"slate"],limits:[text("阈值线","Limits"),"threshold"]
  };
  for(const [panel,keys] of [["flow-buttons",["total","decode","step"]],["load-buttons",["gpu","cpu","vram","limits"]]]){
    const nodes = keys.map(key=>{
      const button = make("button",names[key][0]);
      button.prepend(make("i","",names[key][1]));
      button.type="button";
      button.setAttribute("aria-pressed",String(enabled[key]));
      button.onclick=()=>{
        enabled[key]=!enabled[key];
        button.setAttribute("aria-pressed",String(enabled[key]));
        if(snapshot) paint(snapshot);
      };
      return button;
    });
    set(panel,...nodes);
  }
  const titles = ["Inference monitor","Total throughput","(tok/s and tokens per step)","GPU / CPU utilization (%)","Recent requests","Performance data only"];
  document.querySelectorAll("[data-text]").forEach((n,i)=>{n.textContent=text(n.dataset.text,titles[i]);});
  const columns = lang==="zh" ? ["序号","输入","缓存命中","输出","首字延迟","预填充","解码","总耗时"] :
    ["No.","Prompt","Cache hits","Output","First token","Prefill","Decode","Elapsed"];
  set("headings",...columns.map(s=>make("th",s)));
  set("hold",paused ? text("继续刷新","Resume") : text("暂停刷新","Pause"));
  set("no-requests",text("暂无已完成的请求","No completed requests"));
  set("traffic-empty",text("等待推理数据","Waiting for inference data"));
  set("hardware-empty",text("等待硬件数据","Waiting for hardware data"));
  document.documentElement.lang=lang==="zh"?"zh-Hans":"en";
  document.title="MoE Turbo / "+text("推理监控","Inference monitor");
}

function recent(samples) {
  const body=el("rows");
  body.replaceChildren();
  el("no-requests").hidden=samples.length>0;
  for(const s of samples.slice(-8).reverse()){
    const row=body.insertRow();
    const cells=["#"+s.number,fmt(s.input),unit(s.reused," token"),fmt(s.output),ms(s.ttft_ms),rate(s.prefill),rate(s.decode),sec(s.total_ms)];
    for(const value of cells) row.insertCell().textContent=value;
  }
}

const guides = {
  id:"guides",
  afterDatasetsDraw(chart) {
    const {ctx,chartArea:a,scales:{y}}=chart;
    const gpu=chart.canvas.id==="hardware";
    ctx.save();
    ctx.font='12px Consolas, monospace';
    ctx.textBaseline="middle";
    if(gpu && enabled.limits){
      for(const [limit,name,color] of [[95,text("满载","Max"),palette.bad],[85,"GPU",palette.warn],[80,"CPU",palette.warn]]){
        const top=y.getPixelForValue(limit);
        ctx.strokeStyle=color;
        ctx.globalAlpha=.75;
        ctx.setLineDash([6,6]);
        ctx.beginPath();ctx.moveTo(a.left,top);ctx.lineTo(a.right,top);ctx.stroke();
        ctx.setLineDash([]);ctx.globalAlpha=1;
        if(limit!==80){
          const caption=name+" "+limit+"%";
          ctx.fillStyle="#000";
          ctx.fillRect(a.left+4,top-8,ctx.measureText(caption).width+8,16);
          ctx.fillStyle=color;ctx.fillText(caption,a.left+8,top);
        }
      }
    }
    const ds=chart.data.datasets.find(s=>!s.hidden && s.key!=="step" && Number.isFinite(s.data.at(-1)));
    if(ds){
      const latest=ds.data.at(-1);
      const label=gpu ? pct(latest,0) : fmt(latest,1);
      const color=ds.borderColor;
      const top=Math.max(a.top+9,Math.min(a.bottom-10,y.getPixelForValue(latest)));
      ctx.fillStyle=color;
      ctx.fillRect(a.right+1,top-10,chart.width-a.right-1,20);
      ctx.font='bold 12px Consolas, monospace';ctx.fillStyle="#000";ctx.textAlign="left";
      ctx.fillText(label,a.right+8,top);
    }
    ctx.restore();
  }
};

function plot(id){
  const sensor=id==="hardware";
  const grid={color:"#2e3032",drawTicks:false,lineWidth:1};
  const font={family:"Consolas, Menlo, monospace",size:11};
  const ticks={font,color:"#b1b5b9",padding:7,maxRotation:0};
  const border={color:"#53575a",width:1};
  return new Chart(el(id),{
    type:"line",data:{labels:[],datasets:[]},plugins:[guides],
    options:{
      responsive:true,animation:false,maintainAspectRatio:false,normalized:true,
      layout:{padding:{top:8,left:4,right:0}},
      interaction:{mode:"index",intersect:false},
      plugins:{
        legend:{display:false},
        tooltip:{
          backgroundColor:"#050505",borderColor:"#909090",borderWidth:1,padding:10,cornerRadius:0,
          callbacks:{label:t=>t.dataset.label+"  "+(sensor?pct(t.parsed.y):t.dataset.key==="step"?unit(t.parsed.y," tok"):rate(t.parsed.y))}
        }
      },
      scales:{
        x:{type:"category",grid,border,ticks:{...ticks,autoSkip:true,maxTicksLimit:9}},
        y:{type:"linear",position:"right",beginAtZero:true,max:sensor?100:undefined,
           grid,border,ticks:{...ticks,maxTicksLimit:5,callback:v=>sensor?pct(v,0):fmt(v)},
           afterFit:axis=>{axis.width=axis.chart.width<500?53:72;}},
        volume:{axis:"y",type:"linear",display:false,min:0,max:1}
      }
    }
  });
}
const flowChart=plot("traffic");
const loadChart=plot("hardware");

function line(key,label,color,values,fill=false) {
  const tint=palette[color];
  const item={
    key,label,data:values,borderColor:tint,borderWidth:2.05,pointRadius:0,pointHoverRadius:3,
    fill,pointBackgroundColor:tint,spanGaps:false,tension:0,hidden:!enabled[key],
    order:key==="total"?2:1,
    backgroundColor:context=>{
      const a=context.chart.chartArea;
      if(!a) return "transparent";
      const gradient=context.chart.ctx.createLinearGradient(0,a.top,0,a.bottom);
      gradient.addColorStop(0,tint+"30");gradient.addColorStop(1,tint+"03");
      return gradient;
    }
  };
  if(key==="gpu" || key==="cpu"){
    item.segment={borderColor:seg=>{
      const current=seg.p1.parsed.y;
      return current>=95?palette.bad:tint;
    }};
  }
  return item;
}

function stat(label,value,color) {
  const node=make("span",label+" ");
  node.append(strong(value,color));
  return node;
}

function trends(t,h,points){
  const latest=points.at(-1);
  const times=points.map(item=>clock(item.at));
  const gens=points.map(p=>p.decode);
  const sums=points.map(p=>p.sum);
  const windowLength=points.length;
  const howLong=duration(windowLength);
  const busySeconds=sums.filter(n=>n>0).length;
  const label=text("窗口 ","Window ")+howLong;
  const totalRead=total(points.map(p=>p.read));
  set("flow-values",stat(text("总吞吐","Total"),rate(latest?.sum),"green"),
    stat(text("解码","Decode"),rate(latest?.decode),"cyan"),
    stat(text("本周期","This period"),"+"+fmt(latest?.decode)+" tok",""));
  set("window-total",label+"　"+text("吞吐 ","Total "),strong(fmt(total(sums))+" tok"),
    text("（生成 "," (generated "),fmt(total(gens)),text(" · 预填充 "," · prefill "),fmt(totalRead),text("），处理均速 ","), active avg "),
    strong(rate(total(sums)/busySeconds))," / "+text("峰值 ","peak "),strong(rate(peak(sums))));
  set("since-start",text("开机 ","Uptime ")+duration(t.uptime_s)+text("　累计 ","　Total "),
      strong(fmt(t.tokens+t.read)+" tok"),text(" · 缓存命中 "," · Cache hits "),unit(t.reused," token"));
  const plotValues=a=>scale==="logarithmic"?a.map(v=>v>0?v:null):a;
  flowChart.data.labels=times;
  flowChart.data.datasets=[
    line("total",text("总吞吐","Total"),"green",plotValues(sums),true),
    line("decode",text("解码","Decode"),"cyan",plotValues(gens)),
    {type:"bar",key:"step",label:text("单步词元量","Tokens"),hidden:!enabled.step,
     data:gens,yAxisID:"volume",backgroundColor:"#176b3e",barPercentage:.55,categoryPercentage:1,order:3}
  ];
  flowChart.options.scales.y.type=scale;
  flowChart.options.scales.y.beginAtZero=scale==="linear";
  flowChart.options.scales.y.suggestedMax=busySeconds?peak(sums)*1.09:50;
  flowChart.options.scales.volume.max=Math.max(peak(gens)*4,1);
  flowChart.options.scales.x.ticks.maxTicksLimit=flowChart.width<500?4:9;
  flowChart.update("none");
  el("traffic-empty").hidden=busySeconds>0;
  const records=h.samples.filter(r=>r.at>t.now-span && r.at<=t.now);
  const last=records.at(-1) || {};
  const gpu=records.map(row=>numberOrDash(row.utilization));
  const cpu=records.map(row=>numberOrDash(row.cpu_pct));
  const vram=records.map(row=>ratio(row.vram_used,row.vram_total));
  set("load-values",stat("GPU",pct(last.utilization,0),"cyan"),stat("CPU",pct(last.cpu_pct),"violet"),
     stat(text("显存","VRAM"),pct(vram.at(-1)),"slate"),stat(text("温度","Temp"),unit(last.temp_c,"°C",1),""));
  const average=text(" 均值 "," avg "),maximum=text(" / 峰值 "," / peak ");
  set("window-load",label,"　GPU"+average,strong(pct(mean(gpu))),maximum,strong(pct(peak(gpu))),
                      " · CPU"+average,strong(pct(mean(cpu))),maximum,strong(pct(peak(cpu))));
  set("hardware-note",text("预警线　CPU 80% / GPU 85% · 红线满载 95%","Warning　CPU 80% / GPU 85% · Critical 95%"));
  loadChart.data.labels=records.map(x=>clock(x.at));
  loadChart.data.datasets=[
    line("gpu","GPU","cyan",gpu,true),line("cpu","CPU","violet",cpu),
    line("vram",text("显存","VRAM"),"slate",vram)
  ];
  loadChart.options.scales.x.ticks.maxTicksLimit=loadChart.width<500?4:9;
  loadChart.update("none");
  el("hardware-empty").hidden=valid(cpu).length+valid(gpu).length>0;
}

function paint(data){
  const t=data.traffic;
  const points=(t.series || []).filter(row=>row[0]>=t.now-span && row[0]<t.now)
    .map(([at,read,decode])=>({at,read,decode,sum:read+decode}));
  paintOverview(data,points);
  trends(t,data.hardware,points);
  recent(t.samples);
}

async function refresh(){
  if(paused || busy) return;
  busy=true;
  try{
    const response=await fetch("/status",{cache:"no-store",signal:AbortSignal.timeout(4500)});
    if(!response.ok) throw Error("unavailable");
    const result=await response.json();
    if(paused) return;
    snapshot=result;
    paint(result);
  }catch{
    if(!paused) connection(text("连接中断","Disconnected"),"offline");
  }finally{busy=false;}
}
for (const attr of ["span","scale","lang"]){
  const buttons=document.querySelectorAll("[data-"+attr+"]");
  for(const button of buttons) {
    button.onclick=()=>{
      const value=button.dataset[attr];
      if(attr==="span") span=Number(value);
      if(attr==="scale") scale=value;
      if(attr==="lang"){lang=value;setupControls();}
      for(const sibling of buttons) sibling.setAttribute("aria-pressed",String(button===sibling));
      if(snapshot) paint(snapshot);
    };
  }
}
el("hold").onclick=()=>{
  paused=!paused;
  el("hold").setAttribute("aria-pressed",String(paused));
  set("hold",paused?text("继续刷新","Resume"):text("暂停刷新","Pause"));
  if(paused) connection(text("已暂停","Paused"),"paused");
  else refresh();
};
setupControls();
setInterval(refresh,1000);
refresh();
