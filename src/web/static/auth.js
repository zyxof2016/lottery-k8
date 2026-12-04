/* Same-origin administrator login. Session credentials never enter localStorage. */
(() => {
  let csrf=null, authenticated=false, resolveLogin=null, rejectLogin=null;
  const panel=document.createElement('dialog');
  panel.style.cssText='border:1px solid #cbd5e1;border-radius:12px;padding:24px;max-width:360px;width:90%;font:15px system-ui';
  panel.innerHTML='<form id="admin-form"><h2>管理员登录</h2><p>保存、同步、配置和研究任务需要登录。</p><label>用户名<input name="username" value="admin" autocomplete="username" required style="display:block;margin:8px 0;padding:8px;width:90%"></label><label>密码<input name="password" type="password" autocomplete="current-password" required style="display:block;margin:8px 0;padding:8px;width:90%"></label><p id="admin-error" role="status"></p><button type="submit">登录</button> <button type="button" id="admin-close">取消</button></form>';
  document.body.append(panel);
  const button=document.createElement('button');button.type='button';button.textContent='管理员登录';button.style.cssText='position:fixed;bottom:20px;right:20px;z-index:100;background:#334155;color:white;border:0;border-radius:8px;padding:10px 16px;cursor:pointer';document.body.append(button);
  const ready=fetch('/api/auth/session').then(r=>r.json()).then(s=>{authenticated=s.authenticated;csrf=s.csrf_token;button.textContent=authenticated?'退出管理员':'管理员登录'}).catch(()=>{});
  const close=()=>{panel.close();if(rejectLogin)rejectLogin(new Error('需要管理员登录'));resolveLogin=rejectLogin=null};
  panel.querySelector('#admin-close').onclick=close;panel.addEventListener('cancel',event=>{event.preventDefault();close()});
  const show=()=>new Promise((resolve,reject)=>{resolveLogin=resolve;rejectLogin=reject;panel.showModal();panel.querySelector('[name=password]').focus()});
  panel.querySelector('form').onsubmit=async event=>{
    event.preventDefault();const form=event.target;const error=panel.querySelector('#admin-error');error.textContent='正在登录…';
    try{const response=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:form.username.value,password:form.password.value})});const data=await response.json();if(!response.ok)throw new Error(data.detail);csrf=data.csrf_token;authenticated=true;form.password.value='';button.textContent='退出管理员';panel.close();if(resolveLogin)resolveLogin();resolveLogin=rejectLogin=null}
    catch(e){error.textContent=e.message}
  };
  button.onclick=async()=>{await ready;if(authenticated){await window.authFetch('/api/auth/logout',{method:'POST'});authenticated=false;csrf=null;button.textContent='管理员登录'}else show().catch(()=>{})};
  window.authFetch=async(url,options={})=>{
    await ready;
    if(!['GET','HEAD'].includes((options.method||'GET').toUpperCase())){
      const current=await fetch('/api/auth/session').then(r=>r.json());authenticated=current.authenticated;csrf=current.csrf_token;
      if(!authenticated)await show();
      options={...options,headers:{...options.headers,'X-CSRF-Token':csrf}};
    }
    return fetch(url,options);
  };
})();
