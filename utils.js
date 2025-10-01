/* utils.js
   Core calculation helpers for the ML Simulator.
   Contains:
   - Linear regression (OLS closed form + simple GD)
   - Logistic regression (gradient descent)
   - Naive Bayes (Gaussian)
   - K-means ( Lloyd's )
   - Agglomerative hierarchical clustering (single-link)
   - Decision tree split helper (very small)
   - Bias-variance helpers (train/test error functions)
   Includes small test functions that run on load.
*/

(function(global){
  // simple seeded RNG for reproducibility
  function mulberry32(a) {
    return function() {
      var t = a += 0x6D2B79F5;
      t = Math.imul(t ^ t >>> 15, t | 1);
      t ^= t + Math.imul(t ^ t >>> 7, t | 61);
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    }
  }

  // Helpers
  function mean(arr){
    if(!arr.length) return NaN;
    return arr.reduce((a,b)=>a+b,0)/arr.length;
  }
  function variance(arr){
    const m = mean(arr);
    return arr.reduce((s,x)=>s+(x-m)**2,0)/arr.length;
  }
  function std(arr){ return Math.sqrt(variance(arr)); }

  // Linear regression: closed-form (best-fit)
  function linearOLS(xs, ys){
    // xs: array of x values; ys: array of y values same length
    const n = xs.length;
    if(n===0) return {m:0,b:0};
    const xm = mean(xs), ym = mean(ys);
    let num = 0, den = 0;
    for(let i=0;i<n;i++){ num += (xs[i]-xm)*(ys[i]-ym); den += (xs[i]-xm)**2; }
    const m = den===0 ? 0 : num/den;
    const b = ym - m*xm;
    return {m,b};
  }

  // Linear regression via gradient descent (returns param history if animate)
  function linearGD(xs, ys, lr=0.01, iterations=200, animate=false){
    let m=0,b=mean(ys); // init
    const n = xs.length;
    const history = [];
    for(let it=0; it<iterations; it++){
      let dm=0, db=0;
      for(let i=0;i<n;i++){
        const pred = m*xs[i]+b;
        const err = pred - ys[i];
        dm += (2/n)*err*xs[i];
        db += (2/n)*err;
      }
      m -= lr*dm;
      b -= lr*db;
      if(animate) history.push({m,b});
    }
    return {m,b, history};
  }

  // Predict with logistic (sigmoid)
  function sigmoid(z){ return 1/(1+Math.exp(-z)); }

  // Logistic regression via gradient descent (binary labels 0/1)
  function logisticGD(X, y, lr=0.05, iterations=500){
    // X: array of feature vectors (here we assume single feature arrays of numbers or vectors)
    // For simplicity we'll implement single-feature logistic here (x scalar).
    const n = X.length;
    let w=0, b=0;
    const hist = [];
    for(let it=0; it<iterations; it++){
      let dw=0, db=0;
      for(let i=0;i<n;i++){
        const z = w*X[i] + b;
        const p = sigmoid(z);
        const err = p - y[i];
        dw += err * X[i];
        db += err;
      }
      dw /= n; db /= n;
      w -= lr*dw; b -= lr*db;
      hist.push({w,b});
    }
    return {w,b,history:hist};
  }

  // Naive Bayes (Gaussian) for single numeric feature
  function naiveBayesGaussian(trainX, trainY){
    // trainY values 0..k-1
    const classes = [...new Set(trainY)];
    const stats = {};
    classes.forEach(c=>{
      const xs = trainX.filter((_,i)=>trainY[i]===c);
      stats[c] = {mean:mean(xs), var:variance(xs), prior:xs.length/trainX.length};
    });
    return {
      stats,
      predict: function(x){
        let best = null, bestScore = -Infinity;
        classes.forEach(c=>{
          const s = stats[c];
          const varTerm = s.var || 1e-6;
          const likelihood = (1/Math.sqrt(2*Math.PI*varTerm)) * Math.exp(-((x-s.mean)**2)/(2*varTerm));
          const score = Math.log(likelihood + 1e-12) + Math.log(s.prior + 1e-12);
          if(score > bestScore){ bestScore = score; best = c; }
        });
        return best;
      }
    }
  }

  // Simple KMeans (2D points)
  function kmeans(points, k=3, maxIter=50, seed=1, animate=false){
    // points: [{x,y},...]
    const rng = mulberry32(seed||123);
    const n = points.length;
    // init centers randomly from points
    let centers = [];
    const taken = {};
    while(centers.length < k){
      const idx = Math.floor(rng()*n);
      if(!taken[idx]){ taken[idx]=true; centers.push({...points[idx]}); }
    }
    const history = [{centers: JSON.parse(JSON.stringify(centers))}];
    let labels = new Array(n).fill(0);
    for(let iter=0; iter<maxIter; iter++){
      // assign
      for(let i=0;i<n;i++){
        let best = 0, bestd = Infinity;
        for(let c=0;c<k;c++){
          const d = (points[i].x - centers[c].x)**2 + (points[i].y - centers[c].y)**2;
          if(d < bestd){ bestd = d; best = c; }
        }
        labels[i] = best;
      }
      // update
      const sums = Array(k).fill(0).map(()=>({x:0,y:0,c:0}));
      for(let i=0;i<n;i++){
        const li = labels[i];
        sums[li].x += points[i].x; sums[li].y += points[i].y; sums[li].c++;
      }
      let moved = false;
      for(let c=0;c<k;c++){
        if(sums[c].c===0) continue;
        const nx = sums[c].x / sums[c].c;
        const ny = sums[c].y / sums[c].c;
        if(nx !== centers[c].x || ny !== centers[c].y) moved = true;
        centers[c].x = nx; centers[c].y = ny;
      }
      history.push({centers: JSON.parse(JSON.stringify(centers)), labels: labels.slice()});
      if(!moved) break;
    }
    return {centers, labels, history};
  }

  // Hierarchical clustering (single-link) return merge history
  function hierarchical(points){
    // points: [{x,y},...]
    const clusters = points.map((p,i)=>({id:i, members:[i], x:p.x, y:p.y}));
    const dist = (a,b) => Math.hypot(a.x-b.x,a.y-b.y);
    const history = [];
    while(clusters.length > 1){
      let best = [0,1], bestd = Infinity;
      for(let i=0;i<clusters.length;i++){
        for(let j=i+1;j<clusters.length;j++){
          // single-link: min distance between any member pair (approx using centroids)
          const d = Math.hypot(clusters[i].x - clusters[j].x, clusters[i].y - clusters[j].y);
          if(d < bestd){ bestd = d; best = [i,j]; }
        }
      }
      // merge best[0] & best[1]
      const a = clusters[best[0]], b = clusters[best[1]];
      const merged = {
        id: Math.min(a.id,b.id),
        members: a.members.concat(b.members),
        x: (a.x*a.members.length + b.x*b.members.length)/(a.members.length + b.members.length),
        y: (a.y*a.members.length + b.y*b.members.length)/(a.members.length + b.members.length),
      };
      // remove higher index first
      clusters.splice(best[1],1); clusters.splice(best[0],1);
      clusters.push(merged);
      history.push({merged, distance:bestd, clusters:clusters.map(c=>({members:c.members.slice(), x:c.x, y:c.y}))});
    }
    return {history};
  }

  // Decision tree split helper (very small) — returns best split on one numeric feature
  function bestSplitNumeric(xs, ys, maxDepth=1){
    // returns {threshold, leftPred, rightPred, score}
    const n = xs.length;
    if(n===0) return null;
    // candidate thresholds
    const sorted = xs.map((v,i)=>({v:v,y:ys[i]})).sort((a,b)=>a.v-b.v);
    let best = null;
    for(let i=1;i<n;i++){
      if(sorted[i].v === sorted[i-1].v) continue;
      const thr = (sorted[i].v + sorted[i-1].v)/2;
      const left = sorted.slice(0,i).map(s=>s.y), right = sorted.slice(i).map(s=>s.y);
      const leftMean = mean(left), rightMean = mean(right);
      const leftVar = left.reduce((s,v)=>s+(v-leftMean)**2,0);
      const rightVar = right.reduce((s,v)=>s+(v-rightMean)**2,0);
      const score = -(leftVar + rightVar); // want minimize variance
      if(!best || score > best.score) best = {threshold:thr,leftPred:leftMean,rightPred:rightMean,score};
    }
    return best;
  }

  // Bias-variance helpers: compute MSE on dataset for polynomial fit degree d using OLS basis expansion
  function polyFeatures(x, degree){
    const res = [];
    for(let i=0;i<=degree;i++) res.push(Math.pow(x,i));
    return res;
  }

  function polyOLS(xs, ys, degree){
    // Solve normal equations using simple linear algebra (small n)
    const n = xs.length, m = degree+1;
    // build X matrix (n x m)
    const X = xs.map(x => polyFeatures(x, degree));
    // compute XtX (m x m) and Xty (m)
    const XtX = Array(m).fill(0).map(()=>Array(m).fill(0));
    const Xty = Array(m).fill(0);
    for(let i=0;i<n;i++){
      for(let j=0;j<m;j++){
        Xty[j] += X[i][j]*ys[i];
        for(let k=0;k<m;k++){
          XtX[j][k] += X[i][j]*X[i][k];
        }
      }
    }
    // Solve XtX * w = Xty via naive Gaussian elimination
    const A = XtX.map(row=>row.slice()); const b = Xty.slice();
    // gaussian elimination (m small)
    for(let i=0;i<m;i++){
      // pivot
      let piv = i;
      for(let r=i;r<m;r++) if(Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
      if(i !== piv){ [A[i],A[piv]] = [A[piv],A[i]]; [b[i],b[piv]]=[b[piv],b[i]]; }
      if(Math.abs(A[i][i]) < 1e-12) continue;
      const div = A[i][i];
      for(let k=i;k<m;k++) A[i][k] /= div; b[i] /= div;
      for(let r=0;r<m;r++){
        if(r===i) continue;
        const mult = A[r][i];
        for(let c=i;c<m;c++) A[r][c] -= mult*A[i][c];
        b[r] -= mult*b[i];
      }
    }
    // solution in b
    return b;
  }

  // compute predictions and mse
  function predictPoly(coeffs, x){
    let y=0;
    for(let i=0;i<coeffs.length;i++) y += coeffs[i]*Math.pow(x,i);
    return y;
  }
  function msePred(xs, ys, predictFn){ const n=xs.length; let s=0; for(let i=0;i<n;i++){ const e = predictFn(xs[i])-ys[i]; s+= e*e; } return s/n; }

  // small unit tests to validate core functions
  function runTests(){
    console.log("Running utils.js tests...");
    // linear OLS test
    const xs = [1,2,3,4,5];
    const ys = [2,4,6,8,10];
    const ols = linearOLS(xs, ys); // expect m~2, b~0
    console.assert(Math.abs(ols.m - 2) < 1e-6, "OLS slope should be 2");
    // kmeans simple
    const pts = [{x:0,y:0},{x:0,y:1},{x:10,y:10},{x:11,y:11}];
    const km = kmeans(pts, 2, 10, 42);
    console.assert(km.centers.length===2, "kmeans centers length");
    // naive bayes
    const nb = naiveBayesGaussian([1,2,5,6],[0,0,1,1]);
    const pred = nb.predict(1.1);
    console.assert(pred===0, "naive bayes basic prediction");
    // poly OLS small test: fit quadratic y = x^2
    const xs2 = [0,1,2,3];
    const ys2 = [0,1,4,9];
    const coeffs = polyOLS(xs2, ys2, 2); // approx [0,0,1]
    console.assert(Math.abs(coeffs[2]-1) < 1e-6, "polyOLS coefficient for x^2 should be ~1");
    console.log("utils.js tests completed.");
  }

  // export functions
  global.MLUtils = {
    mean, variance, std,
    linearOLS, linearGD,
    logisticGD,
    naiveBayesGaussian,
    kmeans,
    hierarchical,
    bestSplitNumeric,
    polyOLS, predictPoly, msePred,
    setSeed: (s)=>{ global._rng = mulberry32(s||1); },
    runTests
  };

  // run tests immediately
  setTimeout(runTests, 50);

})(window);
