const { createWorker, PSM } = require('tesseract.js');
const { dirname, join } = require('node:path');
(async () => {
    const worker = await createWorker('eng', 1, {
        langPath: join(__dirname, 'node_modules/@tesseract.js-data/eng/4.0.0_best_int'),
        cachePath: __dirname,
    });
    try {
        await worker.setParameters({ tessedit_pageseg_mode: PSM.SPARSE_TEXT });
        for (const path of process.argv.slice(2)) {
            const { data } = await worker.recognize(path, {}, {blocks: true, hocr: true});
            const page = data.hocr.match(/ocr_page[^>]*bbox 0 0 (\d+) (\d+)/);
            const lines = (data.blocks || []).flatMap(block => block.paragraphs.flatMap(p => p.lines));
            console.log(JSON.stringify({width: Number(page[1]), height: Number(page[2]), lines}));
        }
    } finally { await worker.terminate(); }
})().catch(err => { console.error(err); process.exit(1); });
