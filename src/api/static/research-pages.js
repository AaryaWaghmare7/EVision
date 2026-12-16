"use strict";
(() => {
  const path = window.location.pathname.replace(/\/+$/, "");
  const page = path === "/eda" ? "eda" : path === "/models" ? "models" : "dataset";
  const titles = {
    dataset: ["Dataset Explorer.", "Inspect the data behind the predictive-maintenance investigation."],
    eda: ["Exploratory <span>Analysis.</span>", "Explore the measured patterns, class distributions and weak single-feature signals."],
    models: ["Model <span>Laboratory.</span>", "Compare documented experiments without mixing datasets or prediction tasks."]
  };
  const title = document.getElementById("research-title");
  title.innerHTML = titles[page][0];
  document.getElementById("research-subtitle").textContent = titles[page][1];
  document.querySelectorAll("[data-page]").forEach(section => { section.hidden = section.dataset.page !== page; });
  document.querySelectorAll("[data-nav]").forEach(link => {
    if (link.dataset.nav === page) link.setAttribute("aria-current","page");
  });
  const NS = "http://www.w3.org/2000/svg";
  function node(tag, attrs, text) {
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([key,value]) => el.setAttribute(key,String(value)));
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function chart(hostId, items, opts) {
    const host = document.getElementById(hostId);
    if (!host) return;
    const width = 860, left = opts.left || 190, right = 105, top = 18, row = opts.row || 34;
    const height = Math.max(180, top + items.length*row + 40);
    const svg = node("svg",{viewBox:"0 0 "+width+" "+height,role:"img","aria-label":opts.label || "Research chart"});
    const plotWidth = width-left-right;
    const min = opts.min === undefined ? 0 : opts.min;
    const max = opts.max || Math.max(1,...items.map(d=>d.value));
    const x = v => left + ((v-min)/(max-min))*plotWidth;
    [0,.25,.5,.75,1].forEach(f => {
      const xx = left + f*plotWidth;
      svg.appendChild(node("line",{x1:xx,y1:top-5,x2:xx,y2:height-28,stroke:"#ffffff16","stroke-dasharray":"3 5"}));
      svg.appendChild(node("text",{x:xx,y:height-8,"text-anchor":"middle",class:"axis-label"},opts.tick ? opts.tick(min+f*(max-min)) : (min+f*(max-min)).toFixed(2)));
    });
    if (opts.baseline !== undefined) {
      const bx = x(opts.baseline);
      svg.appendChild(node("line",{x1:bx,y1:top-8,x2:bx,y2:height-28,stroke:"#f5b8c1","stroke-width":2,"stroke-dasharray":"5 4"}));
      svg.appendChild(node("text",{x:Math.min(width-right,bx+5),y:top+8,fill:"#f5b8c1","font-size":10},opts.baselineLabel || "Reference"));
    }
    items.forEach((item,i) => {
      const y = top+i*row+8;
      svg.appendChild(node("text",{x:left-12,y:y+11,"text-anchor":"end",class:"bar-label"},item.label));
      const valueX = x(item.value);
      const startX = opts.baseline !== undefined ? x(opts.baseline) : left;
      const rectX = Math.min(startX,valueX);
      const rectW = Math.max(2,Math.abs(valueX-startX));
      svg.appendChild(node("rect",{x:rectX,y:y,width:rectW,height:15,rx:4,fill:item.color || opts.color || "#D10721","fill-opacity":.86}));
      svg.appendChild(node("circle",{cx:valueX,cy:y+7.5,r:4,fill:"#F5F5F5"}));
      const label = opts.value ? opts.value(item.value) : item.value.toLocaleString();
      svg.appendChild(node("text",{x:Math.min(width-8,valueX+10),y:y+11,class:"bar-value"},label));
    });
    host.replaceChildren(svg);
  }
  if (page === "dataset") {
    chart("dataset-target-chart",[
      {label:"No Failure",value:158061,color:"#8e8993"},
      {label:"Failure",value:17332,color:"#D10721"}
    ],{max:175393,row:48,left:130,label:"Full dataset failure target distribution",value:v=>v.toLocaleString()});
    const features = [
      ["SoC","Battery"],["SoH","Battery"],["Battery_Voltage","Battery"],["Battery_Current","Battery"],["Battery_Temperature","Battery"],["Charge_Cycles","Battery"],
      ["Motor_Temperature","Motor"],["Motor_Vibration","Motor"],["Motor_Torque","Motor"],["Motor_RPM","Motor"],["Power_Consumption","Powertrain"],
      ["Brake_Pad_Wear","Braking"],["Brake_Pressure","Braking"],["Reg_Brake_Efficiency","Braking"],["Tire_Pressure","Chassis"],["Tire_Temperature","Chassis"],
      ["Suspension_Load","Chassis"],["Ambient_Temperature","Environment"],["Ambient_Humidity","Environment"],["Load_Weight","Vehicle"],["Driving_Speed","Vehicle"],
      ["Distance_Traveled","Vehicle"],["Idle_Time","Vehicle"],["Route_Roughness","Environment"]
    ];
    const body = document.getElementById("feature-table-body");
    function renderFeatures(query) {
      body.replaceChildren();
      features.filter(f=>f[0].toLowerCase().includes(query) || f[1].toLowerCase().includes(query)).forEach(f=>{
        const tr=document.createElement("tr");
        [f[0],f[1],"Operational input"].forEach(value=>{const td=document.createElement("td");td.textContent=value;tr.appendChild(td);});
        body.appendChild(tr);
      });
      if (!body.children.length) {const tr=document.createElement("tr"),td=document.createElement("td");td.colSpan=3;td.textContent="No matching features.";tr.appendChild(td);body.appendChild(tr);}
    }
    renderFeatures("");
    document.getElementById("feature-search").addEventListener("input",e=>renderFeatures(e.target.value.trim().toLowerCase()));
  }
  if (page === "eda") {
    const auc = [
      ["SoC",.5065],["Motor_Vibration",.5050],["Motor_RPM",.5049],["Tire_Pressure",.5042],["Route_Roughness",.5040],
      ["Battery_Current",.5039],["Charge_Cycles",.5039],["Tire_Temperature",.5034],["Ambient_Humidity",.5032],["Ambient_Temperature",.5032],
      ["Reg_Brake_Efficiency",.5025],["Brake_Pad_Wear",.5012],["Battery_Voltage",.5012],["Brake_Pressure",.5010],["Driving_Speed",.5010],
      ["Idle_Time",.5017],["Motor_Temperature",.5017],["Battery_Temperature",.5017],["Power_Consumption",.5008],["Motor_Torque",.5007],
      ["Distance_Traveled",.5005],["Load_Weight",.5005],["Suspension_Load",.5003],["SoH",.5001]
    ].sort((a,b)=>b[1]-a[1]);
    chart("eda-auc-chart",auc.map(d=>({label:d[0],value:d[1],color:d[1]>=.5?"#D10721":"#aaa6ad"})),{
      min:.4995,max:.507,baseline:.5,baselineLabel:"Chance = 0.500",row:25,left:205,label:"Orientation-neutral univariate ROC AUC across 24 features",value:v=>v.toFixed(4),tick:v=>v.toFixed(3)
    });
    chart("eda-temporal-chart",[
      {label:"Earliest 80% · train",value:9.8707,color:"#8e8993"},
      {label:"Latest 20% · test",value:9.9262,color:"#D10721"}
    ],{min:0,max:12,row:45,left:175,label:"Failure rate in chronological train and test periods",value:v=>v.toFixed(3)+"%" ,tick:v=>v.toFixed(0)+"%"});
    chart("eda-maintenance-chart",[
      {label:"None",value:122958,color:"#8e8993"},
      {label:"Preventive",value:26242,color:"#D10721"},
      {label:"Corrective",value:17402,color:"#ff8877"},
      {label:"Predictive",value:8791,color:"#e7b5c5"}
    ],{max:130000,row:38,left:125,label:"Maintenance type class distribution",value:v=>v.toLocaleString()});
  }
  if (page === "models") {
    chart("model-comparison-chart",[
      {label:"Logistic · accuracy",value:98.0909,color:"#aaa6ad"},
      {label:"Logistic · macro F1",value:97.5324,color:"#aaa6ad"},
      {label:"Random Forest · accuracy",value:99.4242,color:"#D10721"},
      {label:"Random Forest · macro F1",value:99.2082,color:"#D10721"},
      {label:"HistGradient · accuracy",value:99.3333,color:"#ff8877"},
      {label:"HistGradient · macro F1",value:99.0832,color:"#ff8877"}
    ],{min:95,max:100,row:35,left:205,label:"Experiment 2 supplied test accuracy and macro F1",value:v=>v.toFixed(2)+"%",tick:v=>v.toFixed(0)+"%"});
    chart("model-importance-chart",[
      {label:"Voltage",value:.357753},{label:"Vibration",value:.286546},{label:"Temperature",value:.176897},
      {label:"Current",value:.111762},{label:"Motor Speed",value:.060334},{label:"Ambient Temp",value:.003569},{label:"Humidity",value:.003139}
    ],{max:.4,row:34,left:145,label:"Saved final Random Forest impurity importance",value:v=>(v*100).toFixed(2)+"%"});
  }
})();