const form=document.querySelector('#job-form');const button=form.querySelector('button');
const state=document.querySelector('#state'),bar=document.querySelector('#progress-bar');
const videoInput=document.querySelector('#video-input'),sequenceInput=document.querySelector('#sequence-input');
document.querySelectorAll('input[name="input_mode"]').forEach(input=>input.addEventListener('change',()=>{
 const sequence=input.value==='sequence'&&input.checked;videoInput.hidden=sequence;sequenceInput.hidden=!sequence;
 videoInput.querySelector('input').required=!sequence;sequenceInput.querySelector('input[type=file]').required=sequence;
}));
form.addEventListener('submit',async event=>{event.preventDefault();button.disabled=true;state.textContent='Uploading';
 const response=await fetch('/api/jobs',{method:'POST',body:new FormData(form)});const body=await response.json();
 if(!response.ok){state.textContent=body.error||'Unable to start';button.disabled=false;return}
 document.querySelector('#viewer').innerHTML=`<img src="/api/jobs/${body.job_id}/stream" alt="Live processed video stream">`;
 poll(body.job_id)});
async function poll(id){const response=await fetch(`/api/jobs/${id}`);const job=await response.json();
 state.textContent=job.state[0].toUpperCase()+job.state.slice(1);document.querySelector('#stage').textContent=job.state;bar.style.width=`${job.progress||0}%`;
 if(job.state==='complete'){const lanes=job.summary.lanes||[];document.querySelector('#frames').textContent=job.summary.frames;
  document.querySelector('#lanes').textContent=lanes.length;document.querySelector('#vehicles').textContent=lanes.reduce((n,l)=>n+l.count,0);
  document.querySelector('#viewer').innerHTML=`<div class="viewer-wrap"><video controls playsinline preload="metadata" src="${job.video}?v=${Date.now()}"></video><a href="${job.video}" download>Download processed video</a></div>`;button.disabled=false;return}
 if(job.state==='failed'){state.textContent=job.error;button.disabled=false;return}setTimeout(()=>poll(id),1200)}
