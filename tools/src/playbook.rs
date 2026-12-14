use super::{chrome::Browser, notebooks::BOOKS, site};
use anyhow::{Context, Result, ensure};
use image::imageops::FilterType;
use serde_json::{Value, json};
use std::fs;

fn gallery(browser: &mut Browser) -> Result<Vec<String>> {
    ensure!(
        browser.eval("return el('modelLab').open && !el('mesh').hidden")? == true,
        "expected a WebGL 2 canvas in the open gallery"
    );
    Ok(serde_json::from_value(browser.eval(
        "return Array.from(el('modelSelect').options,o=>o.value)",
    )?)?)
}

fn select(browser: &mut Browser, id: &str) -> Result<()> {
    let value = browser.eval(&format!(
        "const menu=el('modelSelect');menu.value={};
        menu.dispatchEvent(new Event('change'));await frame();return location.hash",
        json!(id)
    ))?;
    ensure!(value == format!("#models/{id}"), "could not select {id}");
    Ok(())
}

pub fn figures(ids: &[&str], write: bool) -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1320, 900, 1.)?;
    browser.open(&format!("{url}#models"))?;
    let all = gallery(&mut browser)?;
    for id in ids {
        ensure!(all.iter().any(|k| k == id), "unknown figure {id}");
    }
    fs::create_dir_all("target/figures")?;
    for id in all
        .iter()
        .filter(|id| ids.is_empty() || ids.contains(&id.as_str()))
    {
        ensure!(
            id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid model ID"
        );
        select(&mut browser, id)?;
        let png = browser
            .download_png()
            .with_context(|| format!("exporting {id}"))?;
        let image = image::load_from_memory(&png)?;
        ensure!(
            (image.width(), image.height()) == (1440, 1244),
            "wrong PNG dimensions"
        );
        fs::write(format!("target/figures/{id}.png"), png)?;
        let poster =
            image
                .crop_imm(0, 128, 1440, 976)
                .resize_exact(1080, 732, FilterType::Lanczos3);
        let dest = format!("target/figures/{id}.webp");
        poster.to_rgb8().save(&dest)?;
        if write {
            fs::copy(&dest, format!("docs/figures/{id}.webp"))?;
        }
        println!("Exported {id} in target/figures");
    }
    Ok(())
}

pub fn cover(write: bool) -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1280, 540, 1.5)?;
    browser.open(&url)?;
    browser.eval(r#"
        const style=document.createElement('style');
        style.textContent=`
            html,body {overflow:hidden}
            header,.actions .textlink,.strip,section,footer,aside,.model-tools,figcaption button {display:none}
            .hero {height:540px; padding:0; width:89%}
            .intro p {max-width:520px; font:16px Plex; margin:28px 0; color:#c1cbcf}
            .intro .button {background:var(--mint); color:#101417; font-size:18px}
            .eyebrow {margin-bottom:30px; font-size:14px; letter-spacing:2px}
            h1 {font-size:102px}
            figcaption {font-size:12px}
            body {background:radial-gradient(ellipse at 87% 45%,#1e2327,#101417 65%)}`;
        document.head.append(style);
        document.querySelector('.intro p').textContent='3D models  /  Rust notebooks  /  Hands-on labs';
        document.querySelector('.eyebrow').lastChild.textContent='Experimental machine learning playbook';
        const link=document.querySelector('.intro .button');
        link.firstChild.textContent='Start learning on GitHub Pages';
        link.querySelector('span').textContent='↗';
        await document.fonts.ready;await frame();await frame();
    "#)?;
    let png = browser.screenshot()?;
    let cover = image::load_from_memory(&png)?;
    ensure!(
        (cover.width(), cover.height()) == (1920, 810),
        "wrong banner dimensions"
    );
    fs::create_dir_all("target/figures")?;
    fs::write("target/figures/banner.png", &png)?;
    if write {
        fs::write("docs/banner.png", png)?;
    }
    println!("Rendered target/figures/banner.png");
    Ok(())
}

fn check_viewer(browser: &mut Browser, width: u32) -> Result<()> {
    browser.resize(width, 850, 1.)?;
    browser.eval("el('modelsLink').click(); await frame()")?;
    let models = gallery(browser)?;
    select(browser, "kde")?;
    let before = browser.screenshot()?;
    browser.eval(
        "el('mesh').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));await frame()",
    )?;
    ensure!(
        before != browser.screenshot()?,
        "rotation did not change the mesh"
    );
    ensure!(
        browser
            .eval("el('resetView').click(); return el('modelResult').value.includes('2 modes')")?
            == true,
        "unexpected KDE peak count"
    );
    ensure!(browser.eval("el('modelValue').value=.36; el('modelValue').oninput();return el('modelResult').value.includes('1 mode ·')")?==true,
        "changing the bandwidth failed");
    if width > 820 {
        browser.download_png()?;
        let playback = browser.eval("
            const button=el('playModel'), slider=el('modelValue');
            button.click();
            const start=slider.value;
            const limit=performance.now()+4500;
            while(slider.value===start && performance.now()<limit) await frame();
            button.click();
            const paused=button.textContent==='Resume' && slider.valueAsNumber>Number(start);
            button.click();
            slider.value=.35; slider.dispatchEvent(new Event('input'));
            if (button.classList.contains('playing')) throw Error('scrub did not pause');
            button.click();
            while(button.classList.contains('playing') && performance.now()<limit) await frame();
            return [start,paused,slider.value,button.textContent,el('modelResult').value.includes('1 mode ·')];
        ")?;
        ensure!(
            playback == json!(["0.07", true, "0.36", "Replay", true]),
            "3D playback failed: {playback}"
        );
    }
    for id in &models {
        select(browser, id)?;
        ensure!(browser.eval("const d=el('modelLab');return d.scrollWidth<=d.clientWidth && !!el('modelResult').value")?==true,
            "missing readout or overflow for {id} at {width}px");
    }
    let selected = browser.eval(
        "el('modelLesson').click();await frame();
        const id=document.querySelector('.lessons [aria-pressed=true]').dataset.model;
        el('lessonModel').click();await frame();return [id,el('modelSelect').value]",
    )?;
    ensure!(
        selected == json!([models.last(), models.last()]),
        "round trip to lesson failed"
    );
    browser.call(
        "Input.dispatchKeyEvent",
        json!({"type":"keyDown","key":"Escape","windowsVirtualKeyCode":27}),
    )?;
    ensure!(
        browser.eval(
            "await frame();await frame();return !!document.querySelector('#modelHome #mesh')"
        )? == true,
        "Escape failed to close gallery"
    );
    Ok(())
}

fn check_motion(browser: &mut Browser) -> Result<()> {
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        browser.eval("window.scrollTo(0,0);await frame();await frame()")?;
        let start = browser.eval(
            "
            el('playPreview').click();await frame();await frame();
            const playing=el('modelLab').open && el('playModel').textContent==='Pause';
            el('closeModels').click();await frame();await frame();
            return playing && !el('playModel').classList.contains('playing');
        ",
        )?;
        ensure!(start == true, "home playback failed at {width}px");
        let ridge = browser.eval(
            "
            el('lab').scrollIntoView();await frame();
            const button=document.querySelector('#lab .play');
            el('alpha').value=80;el('alpha').dispatchEvent(new Event('input'));
            button.click();
            const atZero=el('equation').value;
            const path=el('errors').getAttribute('d');
            el('alpha').value=60;el('alpha').dispatchEvent(new Event('input'));
            return atZero.endsWith('RMSE 1.13') && path!==el('errors').getAttribute('d')
                && !button.classList.contains('playing');
        ",
        )?;
        ensure!(ridge == true, "ridge residuals failed");
        for (id, _) in BOOKS {
            let probe=format!("const id={};",json!(id)) + "
                const card=el('book-'+id), img=card.querySelector('img');
                card.scrollIntoView({block:'center'});await frame();
                const end=performance.now()+5000;
                while(!card.querySelector('.play') && performance.now()<end) await frame();
                await img.decode();
                const control=card.querySelector('.play'), input=card.querySelector('input');
                const {frames}=await (await fetch('notebooks/'+id+'.json')).json();
                control.click();
                if (input.value!=='0' || control.textContent!=='Pause') throw Error('play '+id);
                for (let i=0;i<frames.length;i++) {
                    input.value=i;input.dispatchEvent(new Event('input'));
                    await img.decode();
                    if(img.alt!==frames[i][0] || await (await fetch(img.src)).text()!==frames[i][1])
                        throw Error('wrong frame '+id+' '+i);
                }
                if(control.textContent!=='Replay' || card.scrollWidth>card.clientWidth) throw Error('chart '+id);
                card.querySelector('[data-lab]').click();await frame();
                const selected=el('modelSelect').value;
                if(el('modelBook').hidden || el('modelBook').href!==card.querySelector('a').href)
                    throw Error('missing return link for '+id);
                el('closeModels').click();await frame();await frame();
                return [selected,card.querySelector('a').getAttribute('href')];
            ";
            let result = browser.eval(&probe)?;
            ensure!(
                result == json!([id, format!("notebooks/{id}.html")]),
                "wrong notebook links: {result}"
            );
        }
    }
    Ok(())
}

fn check_benchmarks(browser: &mut Browser, url: &str) -> Result<()> {
    let link = browser.eval(
        "const menu=el('workload');
         menu.value='digits';menu.dispatchEvent(new Event('change'));
         if (el('comparison').hidden || menu.length!==7 || el('pairedRows').rows.length!==4 ||
             !el('pairedInfo').textContent.includes('Accuracy')) throw Error('home comparison');
         return el('compareLink').href",
    )?;
    ensure!(
        link == format!("{url}benchmarks/#digits"),
        "benchmark link: {link}"
    );
    browser.open(link.as_str().unwrap())?;
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        let ok = browser.eval(
            "const end=performance.now()+5000;
             while(!el('pairs').children.length && performance.now()<end) await frame();
             const select=el('experiment'), menu=el('metrics');
             if (select.value!=='digits' || !el('agreement').textContent.startsWith('Label agreement') ||
                 menu.children.length!==7) throw Error('benchmark deep link');
             const {experiments}=await (await fetch('report.json')).json();
             for (const button of menu.children) {
                 button.click();
                 if (el('measure').textContent!==button.textContent ||
                     el('pairs').children.length!==experiments.length ||
                     document.querySelectorAll('.track i').length!==2*experiments.length)
                     throw Error('benchmark chart '+button.textContent);
             }
             el('spread').open=true;
             for (const [i,c] of experiments.entries()) {
                 el('pairs').children[i].click();
                 const rows=el('performance').rows;
                 if (select.value!==c.case || rows[0].cells[1].textContent!==c.rust.fit.median_ms.toFixed(4) ||
                     rows[6].cells[2].textContent!==c.python.inference.peak_mib.toFixed(2) ||
                     el('quality').rows.length!==c.scores.length || document.documentElement.scrollWidth>innerWidth)
                     throw Error('benchmark readout or overflow: '+c.case);
             }
             select.value='digits';select.dispatchEvent(new Event('change'));
             return el('quality').textContent.includes('Macro F1')",
        )?;
        ensure!(ok == true, "benchmark selector failed at {width}px");
    }
    for file in ["report.csv", "report.json"] {
        let bytes = browser.download(&format!(
            "document.querySelector('a[href=\"{file}\"]').click()"
        ))?;
        ensure!(
            bytes == fs::read(format!("docs/benchmarks/{file}"))?,
            "wrong benchmark download: {file}"
        );
    }
    Ok(())
}

fn check_evidence(browser: &mut Browser, url: &str) -> Result<()> {
    browser.open(&format!("{url}reliability/"))?;
    let links = browser.eval(r#"
        const end = performance.now() + 5000;
        while(!el('cards').children.length && performance.now()<end) await frame();
        if(el('total').textContent !== '207' || el('cards').children.length !== 207)
            throw Error('missing evidence inventory: '+el('matches').textContent);
        const paths = new Set(Array.from(document.links, link => link.href));
        for (const path of paths) {
            const u = new URL(path);
            if (u.origin === location.origin) {
                if (!(await fetch(u, {method:'HEAD'})).ok) throw Error('missing '+path);
            } else if (!path.startsWith('https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/')) {
                throw Error('unexpected evidence link '+path);
            }
        }
        return paths.size;
    "#)?;
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        let ok = browser.eval(r#"
            const filter = (id, value) => {el(id).value=value; el(id).dispatchEvent(new Event('input'))};
            filter('module',''); filter('status',''); filter('search','MNIST');
            const cards=el('cards');
            if(cards.children.length!==3) throw Error('dataset filter');
            filter('status','passed'); filter('module','neural_network');
            if(cards.children.length!==1 || !cards.textContent.includes('MLPClassifier'))
                throw Error('combined filters');
            for(const detail of cards.querySelectorAll('details')) detail.open=true;
            await frame();
            const table = cards.querySelector('table.quality');
            if(!table?.caption || !table.querySelector('th[scope=row]') || !table.textContent.includes('Macro F1'))
                throw Error('missing quality table or score');
            if(!cards.textContent.includes('Peak MiB') || !cards.textContent.includes('Extra MiB'))
                throw Error('missing phase-specific memory');
            if(!cards.textContent.includes('cargo xtask benchmark mnist-mlp') ||
               !cards.querySelector('a[href="runs/mnist-mlp.json"]'))
                throw Error('missing benchmark command or raw report');
            if(document.documentElement.scrollWidth>innerWidth) {
                const outside = [...document.querySelectorAll('body *')].filter(node =>
                    !node.closest('.table-wrap') && node.getBoundingClientRect().right>innerWidth);
                throw Error(`evidence overflow at ${innerWidth}px: ${outside.slice(0,5).map(node=>node.outerHTML.slice(0,90))}`);
            }
            filter('module','');filter('status','');filter('search','higgs');
            if(cards.querySelectorAll('a[href^="runs/higgs"]').length!==6 || cards.textContent.includes('SUSY'))
                throw Error('scaling series filter');
            filter('search','KNeighborsClassifier');
            return cards.textContent.includes('panel_distance') && cards.querySelector('a[href^="https://github.com/"]').href.includes('/blob/main/');
        "#)?;
        ensure!(ok == true, "estimator evidence check failed at {width}px");
    }
    println!("Checked {links} evidence links and desktop/mobile filters");
    Ok(())
}

fn check_books(browser: &mut Browser, url: &str) -> Result<()> {
    for (id, _) in BOOKS {
        browser.open(&format!("{url}notebooks/{id}.html"))?;
        let downloaded = browser.download("document.querySelector('a[download]').click()")?;
        ensure!(
            downloaded == fs::read(format!("notebooks/{id}.ipynb"))?,
            "wrong {id} download"
        );
        let cells: Value = serde_json::from_slice(&downloaded)?;
        let expected: Vec<_> = cells["cells"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|cell| cell["cell_type"] == "code")
            .map(|cell| {
                serde_json::from_value::<Vec<String>>(cell["source"].clone()).map(|s| s.concat())
            })
            .collect::<Result<_, _>>()?;
        let visible = browser.eval(
            "
            const chart=document.querySelector('[data-chart]');
            const code=[...document.querySelectorAll('code.language-rust')];
            el('showCode').click();
            if (code.some(c=>c.getClientRects().length) || !chart.clientHeight)
                throw Error('reading mode should hide only code cells');
            el('showCode').click();
            if (code.some(c=>!c.getClientRects().length)) throw Error('hidden Rust cell');
            chart.scrollIntoView({block:'center'});
            const end=performance.now()+5000;
            while (!chart.querySelector('.play') && performance.now()<end) await frame();
            if (!chart.querySelector('.play') || document.documentElement.scrollWidth>innerWidth)
                throw Error('missing or overflowing notebook');
            await Promise.all([...document.querySelectorAll('.reader img')].map(el=>el.decode()));
            return code.map(el=>el.textContent.trimEnd())
        ",
        )?;
        ensure!(
            visible == json!(expected),
            "reader changed the code in {id}"
        );
        let replay = browser.download("document.querySelector('.reader a[download]').click()")?;
        ensure!(
            replay == fs::read(format!("{}/notebooks/{id}-motion.svg", site::SITE))?,
            "wrong SVG replay"
        );
    }
    browser.open(&format!("{url}notebooks/kmeans-motion.svg"))?;
    ensure!(
        browser
            .eval("return getComputedStyle(document.querySelector('.step')).display==='none'")?
            == true,
        "replay ignored reduced motion"
    );
    browser.call(
        "Emulation.setEmulatedMedia",
        json!({"features":[{"name":"prefers-reduced-motion","value":"no-preference"}]}),
    )?;
    let replay=browser.eval("
        const svg=document.documentElement;
        svg.pauseAnimations();
        return [.1,1.2,2.3,3.4,4.5].map(t=>{
            svg.setCurrentTime(t);
            return [...document.querySelectorAll('.step')].findIndex(g=>getComputedStyle(g).visibility==='visible');
        });
    ")?;
    ensure!(
        replay == json!([0, 1, 2, 3, -1]),
        "unexpected animated SVG sequence: {replay}"
    );
    Ok(())
}

pub fn lessons() -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1280, 850, 1.)?;
    browser.open(&format!("{url}#python-api"))?;
    let bound = super::catalog::entries()?
        .iter()
        .filter(|e| e.python)
        .count();
    let matches = browser.eval(
        "const start=performance.now();
        while(el('boundCount').textContent==='…' && performance.now()-start<5000)await frame();
        return el('matches').textContent",
    )?;
    ensure!(
        matches
            .as_str()
            .is_some_and(|s| s.ends_with(&format!("of {bound} estimators"))),
        "incorrect catalog filter: {matches}"
    );
    let mut snippets = vec![];
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {diffusion} = await import('./kernel-data.js');
        const spread = models.find(m=>m.id==='label-spreading');
        return Math.max(...diffusion.map(([, , reference],i) =>
            Math.abs(spread.build(5*(i+1)).height(.61,.42)-reference)));
    ",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-11),
        "label spreading disagrees with Rust at the held-out point: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {probes,estimates} = await import('./imputation-data.js');
        const model = models.find(m=>m.id==='knn-imputer');
        return Math.max(...estimates.flatMap((reference,i) => {
            const {height}=model.build(i+1);
            return probes.map((p,j)=>Math.abs(height(...p)-reference[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "imputation disagrees with Rust: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {checks,posteriors} = await import('./uncertainty-data.js');
        const model = models.find(m=>m.id==='bayesian-ridge');
        return Math.max(...posteriors.flatMap(([,reference],i) => {
            const {height}=model.build(i);
            return checks.map((p,j)=>Math.abs(height(...p)-reference[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "Bayesian predictive uncertainty disagrees with Rust: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {rates,rateChecks} = await import('./rate-data.js');
        const {sketches,angleChecks} = await import('./projection-data.js');
        const poisson = models.find(m=>m.id==='poisson');
        const projection = models.find(m=>m.id==='random-projection');
        const errors = rates.flatMap(([,ref],i)=>{
            const {height} = poisson.build(10+5*i);
            return rateChecks.map((p,j)=>Math.abs(height(...p)-ref[j]));
        });
        return Math.max(...errors,...sketches.flatMap(([,,ref],i)=>{
            const {height} = projection.build(8*(i+1));
            return angleChecks.map((p,j)=>Math.abs(2*height(...p)-ref[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "rate or distance surface disagrees with Rust: {error}"
    );
    let error=browser.eval("
        const {models}=await import('./models.js');
        const {clusterChecks,lloyd,stream,divisions,modes,exemplars,wardCuts,birchTrees,
               prefixes,strengths,partitions}=await import('./cluster-data.js');
        const {mapChecks,stressMaps,paths,localMaps,islands}=await import('./manifold-data.js');
        const {pairedChecks,crossSvd,canonical}=await import('./paired-data.js');
        const {penaltyChecks,groupFits,validations}=await import('./penalty-data.js');
        const {robustChecks,pursuitFits,angleFits,huberFits,consensusFits}=await import('./robust-data.js');
        const {validationChecks,planes,deletedFits,marginFits,logitFits,durationFits}=await import('./validation-data.js');
        const {onlineChecks,windFits,frontFits,supportFits,audioFits,factorFits}=await import('./online-data.js');
        const {nmfChecks,noteFits,pickupFits,topicChecks,topicFits}=await import('./nonnegative-data.js');
        const {sparseChecks,brushFits,thermalFits}=await import('./sparse-data.js');
        const {marginalChecks,parcelFits,rainFits}=await import('./marginal-data.js');
        const {featureChecks,contourFits,gateFits,cafeFits}=await import('./feature-data.js');
        const specs=[['kmeans',lloyd],['mini-batch',stream],['bisecting',divisions],
                     ['mean-shift',modes],['affinity',exemplars],['ward',wardCuts],
                     ['birch',birchTrees],['optics',prefixes],['hdbscan',strengths],['spectral',partitions],
                     ['mds',stressMaps,mapChecks],['isomap',paths,mapChecks],
                     ['lle',localMaps,mapChecks],['tsne',islands,mapChecks],
                     ['pls',crossSvd,pairedChecks],['cca',canonical,pairedChecks],
                     ['multitask',groupFits,penaltyChecks],['elastic-cv',validations,penaltyChecks],
                     ['pursuit',pursuitFits,robustChecks],['lasso-lars',angleFits,robustChecks],
                     ['huber',huberFits,robustChecks],['ransac',consensusFits,robustChecks],
                     ['ridge',planes,validationChecks],['ridge-cv',deletedFits,validationChecks],
                     ['ridge-classifier',marginFits,validationChecks],['logistic-cv',logitFits,validationChecks],
                     ['quantile',durationFits,validationChecks],['sgd-regression',windFits,onlineChecks],
                     ['sgd-classifier',frontFits,onlineChecks],['one-class',supportFits,onlineChecks],
                     ['fastica',audioFits,onlineChecks],['factor-analysis',factorFits,onlineChecks],
                     ['nmf',noteFits,nmfChecks],['mini-batch-nmf',pickupFits,nmfChecks],
                     ['topic-mixtures',topicFits,topicChecks],['dictionary',brushFits,sparseChecks],
                     ['sparse-pca',thermalFits,sparseChecks],['quantile-map',parcelFits,marginalChecks],
                     ['power-map',rainFits,marginalChecks],['bins',contourFits,featureChecks],
                     ['splines',gateFits,featureChecks],['target-encoding',cafeFits,featureChecks]];
        let max=0;
        for(const [id,fits,checks=clusterChecks] of specs) {
            const model=models.find(m=>m.id===id);
            const [lo,hi,step]=model.range;
            if(Math.round((hi-lo)/step)+1!==fits.length) throw Error('slider size: '+id);
            const tolerance=id==='lle'?5.01e-7:1e-12;
            for(let i=0;i<fits.length;i++) {
                const field=model.build(id==='affinity'?hi-step*i:lo+step*i);
                const expected=fits[i].at(-1);
                checks.forEach((p,j)=>{
                    if(!Number.isFinite(field.height(...p)))throw Error('invalid height: '+id);
                    const error=Math.abs(field.probe(...p)-expected[j])/tolerance;
                    if(!(error<=1))throw Error('probe mismatch: '+id+' setting '+i+' sample '+j);
                    max=Math.max(max,error);
                });
            }
        }
        return max;")?;
    ensure!(
        error.as_f64().is_some_and(|v| v <= 1.),
        "surface probes exceeded tolerance by a factor of {error}"
    );
    for width in [1280, 390] {
        check_viewer(&mut browser, width)?;
        let probes=browser.eval("const a=el('offset'), read=()=>el('projectionResult').value;
            a.value=10;el('svd').click(); const first=read();a.value=1;a.oninput();const next=read();
            el('pca').click();return [first,next,read()]")?;
        for (actual, expected) in probes.as_array().unwrap().iter().zip([
            "(10, 0) · error 3.00",
            "(0, 3) · error 1.00",
            "(1, 3) · error 0.00",
        ]) {
            ensure!(
                actual.as_str().is_some_and(|s| s.ends_with(expected)),
                "wrong reconstruction {actual}"
            );
        }
        let lessons: Vec<String> = serde_json::from_value(browser.eval(
            "
            const out=[];
            for(const button of document.querySelectorAll('.lessons button')) {
                button.click();
                if(button.getAttribute('aria-pressed')!=='true') throw Error('inactive lesson');
                for(const lang of ['rust','python']){
                    el(lang).click();
                    if(document.documentElement.scrollWidth>innerWidth || !el('sample').textContent)
                        throw Error('empty or overflowing '+button.textContent);
                    if(lang==='rust')out.push(el('sample').textContent);
                }
            }
            return out;",
        )?)?;
        ensure!(!lessons.is_empty(), "no lessons rendered");
        if snippets.is_empty() {
            snippets = lessons;
        } else {
            ensure!(lessons == snippets, "mobile snippets differ");
        }
    }
    check_motion(&mut browser)?;
    ensure!(
        browser.eval("return el('evidenceLink').href")? == format!("{url}reliability/"),
        "missing link to estimator evidence"
    );
    check_benchmarks(&mut browser, &url)?;
    check_evidence(&mut browser, &url)?;
    check_books(&mut browser, &url)?;
    browser.call("Page.addScriptToEvaluateOnNewDocument",json!({"source":"
        const get=HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext=function(type,...opts){return type==='webgl2'?null:get.call(this,type,...opts)}"}))?;
    browser.open(&format!("{url}?static#models/knn"))?;
    let fallback=browser.eval("await el('poster').decode();return [el('modelSelect').value,el('modelValue').hidden && el('playModel').hidden && el('playPreview').hidden,el('poster').src.endsWith('/knn.webp')]")?;
    ensure!(
        fallback == json!(["knn", true, true]),
        "static preview failed"
    );
    drop(browser);
    let code: String = snippets
        .iter()
        .enumerate()
        .map(|(i, rust)| {
            format!("mod lesson_{i} {{\n{rust}\n#[test] fn run() {{ main().unwrap(); }}\n}}\n")
        })
        .collect();
    super::external(&code, false, true)?;
    println!(
        "Verified {} Rust lessons, {} animated notebooks, paired benchmarks, 3D playback, downloads, WebP fallback and both layouts",
        snippets.len(),
        BOOKS.len()
    );
    Ok(())
}

pub fn live() -> Result<()> {
    let mut browser = Browser::launch()?;
    browser.resize(1280, 850, 1.)?;
    browser.open("https://dmoliveira.github.io/scikit-learn-in-rust/#models/kernel-pca")?;
    let ids = gallery(&mut browser)?;
    let local: serde_json::Value = serde_json::from_slice(&fs::read("docs/estimators.json")?)?;
    let deployed =
        browser.eval("return (await fetch('estimators.json',{cache:'no-store'})).json()")?;
    ensure!(
        deployed == local,
        "published inventory differs from local checkout"
    );
    for filename in [
        "index.html",
        "models.js",
        "playbook.js",
        "viewer.js",
        "style.css",
        "viewer.css",
        "highlight.js",
        "motion.js",
        "notebooks.css",
        "benchmarks/index.html",
        "benchmarks/report.json",
        "benchmarks/report.csv",
        "reliability/index.html",
        "reliability/style.css",
        "reliability/app.js",
        "reliability/evidence.json",
    ] {
        let deployed = browser.eval(&format!(
            "return (await fetch('{filename}',{{cache:'no-store'}})).text()"
        ))?;
        ensure!(
            deployed == fs::read_to_string(format!("docs/{filename}"))?,
            "published {filename} differs from checkout"
        );
    }
    for (id, _) in BOOKS {
        let deployed = browser.eval(&format!(
            "return (await fetch('notebooks/{id}.ipynb',{{cache:'no-store'}})).text()"
        ))?;
        ensure!(
            deployed == fs::read_to_string(format!("notebooks/{id}.ipynb"))?,
            "published {id} notebook differs from checkout"
        );
    }
    let count = browser.eval("return document.querySelectorAll('.lessons button').length")?;
    ensure!(
        browser.eval("return el('modelSelect').value")? == "kernel-pca",
        "kernel PCA deep link failed"
    );
    select(&mut browser, "kernel-ridge")?;
    ensure!(
        browser.eval("return el('modelResult').value.includes('0.454')")? == true,
        "unexpected ridge prediction"
    );
    println!(
        "Published inventory, paired benchmarks, {} interactive models, {} notebooks and {count} lessons verified",
        ids.len(),
        BOOKS.len()
    );
    Ok(())
}
