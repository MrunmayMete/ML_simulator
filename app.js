/* app.js
   Handles UI, interactive Plotly visualizations, example presets, animations,
   and connects to utils functions from utils.js.
*/

(function(){
  // Shortcuts to DOM
  const taskSelect = document.getElementById('taskSelect');
  const genLinearBtn = document.getElementById('genLinearBtn');
  const genClusterBtn = document.getElementById('genClusterBtn');
  const nPoints = document.getElementById('nPoints');
  const nPointsNum = document.getElementById('nPointsNum');
  const noise = document.getElementById('noise');
  const noiseNum = document.getElementById('noiseNum');
  const runBtn = document.getElementById('runBtn');
  const resetBtn = document.getElementById('resetBtn');
  const stepBtn = document.getElementById('stepBtn');
  const plotDiv = document.getElementById('plot');
  const explainSteps = document.getElementById('explainSteps');
  const stepText = document.getElementById('stepText');
  const diag = document.getElementById('diagText');
  const showDiagnostics = document.getElementById('showDiagnostics');
  const showGrid = document.getElementById('showGrid');
  const colorblind = document.getElementById('colorblind');

  // param groups
  const linregParams = document.getElementById('linregParams');
  const logisticParams = document.getElementById('logregParams');
  const kmeansParams = document.getElementById('kmeansParams');
  const dtParams = document.getElementById('dtParams');
  const bvParams = document.getElementById('bvParams');

  // example buttons
  const examples = document.querySelectorAll('.example');

  // state
  let state = {
    points: [], // {x,y,label?}
    labels: [], // for classification
    algorithm: 'linreg',
    animateId: null,
    dragPoint: null,
    plotData: null,
    diagOn: false,
    colorblindPalette: false
  };

  // palette
  function palette(i){
    const cb = state.colorblindPalette;
    const pal = cb ? ['#0072B2','#D55E00','#009E73','#CC79A7','#F0E442'] : ['#6366f1','#ef4444','#10b981','#f59e0b','#06b6d4'];
    return pal[i % pal.length];
  }

  // sync range and number inputs
  nPoints.addEventListener('input', ()=>{ nPointsNum.value = nPoints.value; });
  nPointsNum.addEventListener('input', ()=>{ nPoints.value = nPointsNum.value; });
  noise.addEventListener('input', ()=>{ noiseNum.value = noise.value; });
  noiseNum.addEventListener('input', ()=>{ noise.value = noiseNum.value; });

  // show/hide param groups based on algorithm
  function updateParamUI(){
    const alg = taskSelect.value;
    linregParams.classList.toggle('hidden', alg !== 'linreg');
    logisticParams.classList.toggle('hidden', alg !== 'logreg');
    kmeansParams.classList.toggle('hidden', alg !== 'kmeans');
    dtParams.classList.toggle('hidden', alg !== 'decisiontree');
    bvParams.classList.toggle('hidden', alg !== 'biasvariance');
  }
  taskSelect.addEventListener('change', ()=>{
    state.algorithm = taskSelect.value;
    updateParamUI();
    setExampleDefaults(taskSelect.value);
  });

  // generate sample datasets
  function rnd(seed){
    if(window._rng) return window._rng();
    return Math.random();
  }
  function generateLinear(n=200, noiseLevel=10, outlier=false, seed=null){
    if(seed) MLUtils.setSeed(seed);
    const xs = []; const ys = [];
    for(let i=0;i<n;i++){
      const x = (i/(n-1))*10 - 5; // -5..5
      const y = 1.8 * x + 2 + (rnd()*2-1)*(noiseLevel/10);
      xs.push(x); ys.push(y);
    }
    if(outlier){
      ys[Math.floor(n*0.1)] += 40;
    }
    state.points = xs.map((x,i)=>({x:x, y:ys[i]}));
    state.labels = [];
    renderPlot();
  }

  function generateClusters(n=200, k=3, seed=null){
    if(seed) MLUtils.setSeed(seed);
    const pts = [];
    const base = [];
    for(let i=0;i<k;i++){
      base.push({cx: (Math.random()*8-4), cy: (Math.random()*8-4)});
    }
    for(let i=0;i<n;i++){
      const c = Math.floor(Math.random()*k);
      const rx = (Math.random()*0.8-0.4);
      const ry = (Math.random()*0.8-0.4);
      pts.push({x: base[c].cx + rx, y: base[c].cy + ry, label:c});
    }
    state.points = pts; state.labels = pts.map(p=>p.label);
    renderPlot();
  }

  // initial generation
  generateLinear(parseInt(nPoints.value), parseInt(noise.value));

  // Plot rendering with Plotly
  function renderPlot(highlightIdx=null){
    const pts = state.points;
    // default scatter
    const trace = {
      x: pts.map(p=>p.x), y: pts.map(p=>p.y),
      mode: 'markers', type:'scatter',
      marker:{size:8, color: pts.map((p,i)=> typeof p.label !== 'undefined' ? palette(p.label) : palette(0) ), opacity:0.9},
      hoverinfo:'x+y',
      text: pts.map((p,i)=>`#${i}`)
    };

    const layout = {
      margin:{l:50,r:20,t:40,b:50},
      xaxis:{title:'x', zeroline:true, showgrid: showGrid.checked},
      yaxis:{title:'y', zeroline:true, showgrid: showGrid.checked},
      dragmode:'select'
    };

    Plotly.react(plotDiv, [trace], layout, {responsive:true});
    enablePointDrag();
  }

  // enable dragging of points in plotly
  function enablePointDrag(){
    plotDiv.on('plotly_click', function(data){
      // click target - we'll implement drag start via mousedown on point
    });

    // implement dragging by catching plotly_relayout with mouse events
    // simpler: implement double-click to remove or to edit; for drag we implement custom overlay
    // We'll bind pointerdown on SVG points (Plotly draws them) — not fully robust across versions but works
    setTimeout(()=>{
      const nodes = plotDiv.querySelectorAll('.point');
      // fallback: listen to 'plotly_restyle' for marker changes
    },50);

    // attach 'plotly_selected' to allow selecting points
    plotDiv.on('plotly_selected', function(e){
      if(!e) return;
      // highlight selected points
      const inds = e.points.map(p=>p.pointIndex);
      highlightPoints(inds);
    });
  }

  function highlightPoints(inds){
    // TODO: visual highlight - for now debug
    // This function is a placeholder for additional interactions
  }

  // Run simulations
  async function runSimulation(){
    const alg = state.algorithm;
    if(alg === 'linreg'){
      await runLinearRegression();
    } else if(alg === 'logreg'){
      await runLogisticRegression();
    } else if(alg === 'naivebayes'){
      await runNaiveBayes();
    } else if(alg === 'kmeans'){
      await runKMeans();
    } else if(alg === 'hierarchical'){
      await runHierarchical();
    } else if(alg === 'decisiontree'){
      await runDecisionTree();
    } else if(alg === 'biasvariance'){
      await runBiasVariance();
    }
  }

  // Linear Regression demo
  async function runLinearRegression(){
    // get data (use x, y)
    const xs = state.points.map(p=>p.x);
    const ys = state.points.map(p=>p.y);
    // closed form
    const ols = MLUtils.linearOLS(xs, ys);
    // display line
    const lineX = [Math.min(...xs)-1, Math.max(...xs)+1];
    const lineY = lineX.map(x=>ols.m*x + ols.b);

    const traceData = [
      {x: xs, y: ys, mode:'markers', type:'scatter', marker:{size:8, color: '#6366f1'}, name:'Data'},
      {x: lineX, y: lineY, mode:'lines', name:'OLS fit', line:{color:'#ef4444', width:3}}
    ];
    const layout = {margin:{l:50,r:20,t:40,b:50}, xaxis:{title:'x'}, yaxis:{title:'y'}};
    Plotly.react(plotDiv, traceData, layout);
    // diagnostics
    const preds = xs.map(x=>ols.m*x+ols.b);
    const mse = MLUtils.msePred(xs, ys, x=>ols.m*x+ols.b);
    showExplanation(`I fit a straight line using ordinary least squares. The slope m = ${ols.m.toFixed(3)}, intercept b = ${ols.b.toFixed(3)}.\nMean squared error (MSE) = ${mse.toFixed(3)}.\nI draw the red regression line as the model prediction.`);

    updateDiagnostics({m:ols.m, b:ols.b, mse});
  }

  // Logistic regression demo (single feature)
  async function runLogisticRegression(){
    // prepare synthetic binary labels from y>threshold
    // convert points to X and labels
    const xs = state.points.map(p=>p.x);
    const ys = state.points.map(p=> p.y > mean(state.points.map(p=>p.y)) ? 1 : 0);
    const iter = parseInt(document.getElementById('logIter').value);
    const lr = parseFloat(document.getElementById('logLR').value);
    const result = MLUtils.logisticGD(xs, ys, lr, iter);
    const w = result.w, b = result.b;
    // produce curve and decision boundary (x at p=0.5)
    const xvals = [];
    const xmin = Math.min(...xs)-1, xmax = Math.max(...xs)+1;
    for(let t=0;t<201;t++) xvals.push(xmin + (xmax-xmin)*t/200);
    const probs = xvals.map(x=>1/(1+Math.exp(-(w*x + b))));
    // plot data colored by label
    const trace0 = {x: state.points.filter((p,i)=>ys[i]===0).map(p=>p.x), y: state.points.filter((p,i)=>ys[i]===0).map(p=>p.y), mode:'markers', type:'scatter', name:'class 0', marker:{color:palette(0)}};
    const trace1 = {x: state.points.filter((p,i)=>ys[i]===1).map(p=>p.x), y: state.points.filter((p,i)=>ys[i]===1).map(p=>p.y), mode:'markers', type:'scatter', name:'class 1', marker:{color:palette(1)}};
    const probTrace = {x:xvals, y:probs, yaxis:'y2', mode:'lines', name:'P(y=1|x)', line:{dash:'dot', color:'#ef4444'}};
    const layout = {margin:{l:50,r:60,t:40,b:50}, xaxis:{title:'x'}, yaxis:{title:'y'}, yaxis2:{overlaying:'y', side:'right', title:'P(class 1)'}};
    Plotly.react(plotDiv, [trace0, trace1, probTrace], layout);
    showExplanation(`I created binary labels then ran logistic regression by gradient descent. The learned weight w=${w.toFixed(3)}, bias b=${b.toFixed(3)}. The dotted curve shows predicted probability of class 1 as a function of x.`);
    updateDiagnostics({w,b});
  }

  // Naive Bayes demo
  async function runNaiveBayes(){
    // use single numeric feature x and classes by threshold of y
    const xs = state.points.map(p=>p.x);
    const ybin = state.points.map(p=> p.y > mean(state.points.map(p=>p.y)) ? 1 : 0);
    const nb = MLUtils.naiveBayesGaussian(xs, ybin);
    // visualize class pdfs
    const xvals = [];
    const xmin = Math.min(...xs)-1, xmax = Math.max(...xs)+1;
    for(let t=0;t<201;t++) xvals.push(xmin + (xmax-xmin)*t/200);
    const pdf0 = xvals.map(x=>{
      const s = nb.stats[0]; const v = s.var||1e-6;
      return (1/Math.sqrt(2*Math.PI*v))*Math.exp(-((x-s.mean)**2)/(2*v));
    });
    const pdf1 = xvals.map(x=>{
      const s = nb.stats[1]; const v = s.var||1e-6;
      return (1/Math.sqrt(2*Math.PI*v))*Math.exp(-((x-s.mean)**2)/(2*v));
    });
    const traceData = [
      {x: state.points.filter((p,i)=>ybin[i]===0).map(p=>p.x), y: state.points.filter((p,i)=>ybin[i]===0).map(p=>p.y), mode:'markers', name:'class0', marker:{color:palette(0)}},
      {x: state.points.filter((p,i)=>ybin[i]===1).map(p=>p.x), y: state.points.filter((p,i)=>ybin[i]===1).map(p=>p.y), mode:'markers', name:'class1', marker:{color:palette(1)}},
      {x: xvals, y: pdf0.map(v=>v*4), mode:'lines', name:'pdf0', yaxis:'y2', line:{color:palette(0)}},
      {x: xvals, y: pdf1.map(v=>v*4), mode:'lines', name:'pdf1', yaxis:'y2', line:{color:palette(1)}}
    ];
    const layout = {margin:{l:50,r:60,t:40,b:50}, xaxis:{title:'x'}, yaxis:{title:'y'}, yaxis2:{overlaying:'y', side:'right', showgrid:false}};
    Plotly.react(plotDiv, traceData, layout);
    showExplanation(`I used Gaussian Naive Bayes: each class's feature distribution is approximated by a Gaussian. The right-side curves are the estimated PDFs (scaled).`);
    updateDiagnostics({stats: nb.stats});
  }

  // KMeans demo
  async function runKMeans(){
    // cluster on point coords
    const pts = state.points.map(p=>({x:p.x, y:p.y}));
    const k = parseInt(document.getElementById('kClusters').value);
    const animate = document.getElementById('kAnimate').checked;
    const seed = parseInt(document.getElementById('seedInput').value) || 42;
    const res = MLUtils.kmeans(pts, k, 100, seed, animate);
    // plot final clusters and centers
    const traces = [];
    for(let c=0;c<k;c++){
      const clusterPts = pts.filter((p,i)=>res.labels[i]===c);
      traces.push({x: clusterPts.map(p=>p.x), y: clusterPts.map(p=>p.y), mode:'markers', type:'scatter', name:`cluster ${c}`, marker:{color:palette(c)}});
    }
    const centerTrace = {x: res.centers.map(c=>c.x), y: res.centers.map(c=>c.y), mode:'markers', marker:{size:14, symbol:'x', color:'#111827'}, name:'centers'};
    traces.push(centerTrace);
    Plotly.react(plotDiv, traces, {margin:{l:50,r:20,t:40,b:50}});
    showExplanation(`I ran K-Means (k=${k}). Final centroids shown with X marks. The algorithm iteratively assigned points to nearest centroid and updated centers to minimize within-cluster squared distances.`);
    updateDiagnostics({centers:res.centers});
  }

  // Hierarchical
  async function runHierarchical(){
    const pts = state.points.map(p=>({x:p.x,y:p.y}));
    const res = MLUtils.hierarchical(pts);
    // show initial points and no dendrogram (would need svg). We'll show cluster color for last merge state
    const last = res.history[res.history.length-1];
    // last.clusters may not be present at final small implementations; fallback to initial
    const traces = [{x:state.points.map(p=>p.x), y:state.points.map(p=>p.y), mode:'markers', type:'scatter', marker:{color:palette(0)}}];
    Plotly.react(plotDiv, traces, {margin:{l:50,r:20,t:40,b:50}});
    showExplanation(`Agglomerative hierarchical clustering was performed. The merge history is available in diagnostics. A full dendrogram view can be added later.`);
    updateDiagnostics({history:res.history});
  }

  // Decision tree helper demo (1D split)
  async function runDecisionTree(){
    // Best numeric split on x predicting y
    const xs = state.points.map(p=>p.x);
    const ys = state.points.map(p=>p.y);
    const split = MLUtils.bestSplitNumeric(xs, ys);
    if(!split){
      showExplanation("No valid split found (data too small).");
      return;
    }
    // visualize split line
    const leftX = state.points.filter(p=>p.x <= split.threshold).map(p=>p.x);
    const leftY = state.points.filter(p=>p.x <= split.threshold).map(p=>p.y);
    const rightX = state.points.filter(p=>p.x > split.threshold).map(p=>p.x);
    const rightY = state.points.filter(p=>p.x > split.threshold).map(p=>p.y);
    const trace = [
      {x:leftX, y:leftY, mode:'markers', name:'left', marker:{color:palette(0)}},
      {x:rightX, y:rightY, mode:'markers', name:'right', marker:{color:palette(1)}},
      {x:[split.threshold, split.threshold], y:[Math.min(...ys)-1, Math.max(...ys)+1], mode:'lines', name:'split', line:{dash:'dash', color:'#111827'}}
    ];
    Plotly.react(plotDiv, trace, {margin:{l:50,r:20,t:40,b:50}});
    showExplanation(`I searched for the best split on x. Threshold = ${split.threshold.toFixed(3)}. Left pred ~${split.leftPred.toFixed(3)}, right pred ~${split.rightPred.toFixed(3)}.`);
    updateDiagnostics(split);
  }

  // Bias-variance demo: polynomial fitting of degrees
  async function runBiasVariance(){
    // split dataset into train/test
    const xs = state.points.map(p=>p.x);
    const ys = state.points.map(p=>p.y);
    const combined = xs.map((x,i)=>({x:x,y:ys[i]}));
    // shuffle
    combined.sort(()=>Math.random()-0.5);
    const ntrain = Math.floor(0.7*combined.length);
    const train = combined.slice(0,ntrain); const test = combined.slice(ntrain);
    const maxDeg = parseInt(document.getElementById('bvMaxDeg').value);
    document.getElementById('bvMaxDegLabel').innerText = maxDeg;
    const trainErr = [], testErr = [], degs = [];
    for(let d=0; d<=maxDeg; d++){
      const coeffs = MLUtils.polyOLS(train.map(p=>p.x), train.map(p=>p.y), d);
      const trainMSE = MLUtils.msePred(train.map(p=>p.x), train.map(p=>p.y), x=>MLUtils.predictPoly(coeffs,x));
      const testMSE = MLUtils.msePred(test.map(p=>p.x), test.map(p=>p.y), x=>MLUtils.predictPoly(coeffs,x));
      trainErr.push(trainMSE); testErr.push(testMSE); degs.push(d);
    }
    // plot curve and error
    const traces = [
      {x:degs, y:trainErr, mode:'lines+markers', name:'train MSE', line:{color:palette(0)}},
      {x:degs, y:testErr, mode:'lines+markers', name:'test MSE', line:{color:palette(1)}}
    ];
    Plotly.react(plotDiv, traces, {margin:{l:50,r:20,t:40,b:50}, xaxis:{title:'model complexity (degree)'}, yaxis:{title:'MSE'}});
    showExplanation(`I fit polynomial models of degree 0..${maxDeg}. The plot shows training and testing MSE vs complexity. When test error rises while train error falls, that indicates overfitting.`);
    updateDiagnostics({trainErr,testErr});
  }

  // helper to show explanation text (first person teacher tone)
  function showExplanation(text){
    if(explainSteps.checked){
      // break into short numbered steps where possible
      const sentences = text.split('\n').map(s=>s.trim()).filter(s=>s);
      let out = sentences.map((s,i)=>`${i+1}. ${s}`).join('\n\n');
      stepText.textContent = out;
    } else {
      stepText.textContent = text;
    }
  }

  function updateDiagnostics(obj){
    if(!showDiagnostics.checked) { document.getElementById('diagnostic').classList.add('hidden'); return; }
    const lines = [];
    for(const k in obj){
      const v = obj[k];
      lines.push(`${k}: ${JSON.stringify(v).slice(0,200)}`);
    }
    diag.innerText = lines.join('\n');
    document.getElementById('diagnostic').classList.remove('hidden');
  }

  // set example presets
  function setExampleDefaults(name){
    if(name === 'linreg') generateLinear(200,10,false);
    if(name === 'kmeans') generateClusters(200,3);
    // others as needed
  }

  // Example buttons
  document.querySelectorAll('.example').forEach(btn=>{
    btn.addEventListener('click', ()=>{
      const ex = btn.dataset.example;
      if(ex === 'lin_easy'){ nPoints.value = 200; noise.value = 6; generateLinear(200,6,false); taskSelect.value='linreg'; taskSelect.dispatchEvent(new Event('change'));}
      if(ex === 'lin_outlier'){ nPoints.value = 200; noise.value = 6; generateLinear(200,6,true); taskSelect.value='linreg'; taskSelect.dispatchEvent(new Event('change'));}
      if(ex === 'cluster_3'){ nPoints.value = 300; generateClusters(300,3); taskSelect.value='kmeans'; taskSelect.dispatchEvent(new Event('change'));}
    });
  });

  // Button handlers
  genLinearBtn.addEventListener('click', ()=> generateLinear(parseInt(nPoints.value), parseInt(noise.value)));
  genClusterBtn.addEventListener('click', ()=> generateClusters(parseInt(nPoints.value), parseInt(document.getElementById('kClusters').value)));
  runBtn.addEventListener('click', ()=> runSimulation());
  resetBtn.addEventListener('click', ()=> generateLinear(parseInt(nPoints.value), parseInt(noise.value)));

  // keyboard shortcuts
  document.addEventListener('keydown', (e)=>{
    if(e.key==='r' || e.key==='R') runSimulation();
    if(e.key==='s' || e.key==='S') { stepBtn.click(); }
    if(e.key==='e' || e.key==='E'){ exportPNG(); }
  });

  // export png (Plotly)
  window.exportPNG = function(){
    Plotly.toImage(plotDiv, {format:'png', height:600, width:900}).then(function(url){
      const a = document.createElement('a'); a.href = url; a.download = 'ml_simulation.png'; a.click();
    });
  };

  // toggle explain collapse
  document.getElementById('toggleExplain').addEventListener('click', ()=>{
    const content = document.getElementById('explainContent');
    content.classList.toggle('hidden');
    const pressed = content.classList.contains('hidden') ? 'false' : 'true';
    document.getElementById('toggleExplain').setAttribute('aria-pressed', pressed);
  });

  // showDiagnostics
  showDiagnostics.addEventListener('change', ()=> updateDiagnostics({note:'toggle'}));

  // colorblind toggle
  colorblind.addEventListener('change', ()=> { state.colorblindPalette = colorblind.checked; renderPlot(); });

  // initial UI state
  updateParamUI();

})();
