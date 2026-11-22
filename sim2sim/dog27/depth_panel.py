"""Browser display shared by Dog27 depth policies."""
DEPTH_HTML = """
<section><p>Student 深度图 · 最新帧（近亮远暗）</p>
<canvas id="student-depth" width="64" height="48"
style="width:256px;max-width:100%;image-rendering:pixelated"></canvas></section>
<script>
const sdCanvas=document.getElementById('student-depth');
const sdCtx=sdCanvas.getContext('2d');
const sdImage=sdCtx.createImageData(64,48);
async function updateStudentDepth(){
  try {
    const state=await fetch('/api/state').then(r=>r.json());
    if(!state.student_depth) return;
    const bytes=atob(state.student_depth);
    for(let i=0;i<bytes.length;i++){
      const v=bytes.charCodeAt(i);
      sdImage.data.set([v,v,v,255],i*4);
    }
    sdCtx.putImageData(sdImage,0,0);
  } catch(e){}
}
setInterval(updateStudentDepth,100);
</script>
"""

LEFT_DEPTH_HTML = DEPTH_HTML.replace('<section>', '<section id="student-depth-panel">', 1).replace(
    'setInterval(updateStudentDepth,100);', '''
const depthPanel=document.getElementById('student-depth-panel');
const simView=document.getElementById('simview');
if(simView){
  const views=document.createElement('div');
  views.className='dog27-paired-views';
  simView.before(views);
  views.append(depthPanel,simView);
}
updateStudentDepth();
setInterval(updateStudentDepth,50);
''') + """
<style>
.dog27-paired-views {
  display:grid;
  grid-template-columns:minmax(120px, 1fr) minmax(0, 3fr);
  align-items:start;
  gap:12px;
}
#student-depth-panel {margin:0;padding:12px;}
#student-depth-panel p {margin:0 0 8px;}
#student-depth-panel canvas {
  display:block;
  width:100% !important;
  height:auto;
  background:#111827;
}
@media (max-width:540px) {
  .dog27-paired-views {grid-template-columns:minmax(0, 1fr);}
  #student-depth-panel {max-width:256px;}
}
</style>
"""
