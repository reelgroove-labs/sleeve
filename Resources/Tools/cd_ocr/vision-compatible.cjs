const { createWorker, PSM } = require('tesseract.js');
const { dirname, join } = require('node:path');
(async () => {
    const worker = await createWorker('eng', 1, {
        langPath: join(__dirname, 'node_modules/@tesseract.js-data/eng/4.0.0_best_int'),
        // Never read a user cache or write trained data into the signed app.
        cacheMethod: 'none',
    });
    try {
        const args = process.argv.slice(2);
        if (args[0] === 'stdin') {
            if (args.length !== 5 || args[1] !== 'stdout' || args[2] !== '--psm' ||
                !Object.values(PSM).map(String).includes(args[3]) || args[4] !== 'tsv')
                throw new Error('Unsupported word-box request');
            await worker.setParameters({ tessedit_pageseg_mode: args[3] });
            const bytes = require('node:fs').readFileSync(0);
            const { data } = await worker.recognize(bytes, {}, { tsv: true });
            if (typeof data.tsv !== 'string') throw new Error('Missing word boxes');
            if (!data.tsv.startsWith('level\t'))
                process.stdout.write('level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n');
            process.stdout.write(data.tsv);
            return;
        }
        await worker.setParameters({ tessedit_pageseg_mode: PSM.SPARSE_TEXT });
        for (const path of process.argv.slice(2)) {
            const { data } = await worker.recognize(path, {}, {blocks: true, hocr: true});
            const page = data.hocr.match(/ocr_page[^>]*bbox 0 0 (\d+) (\d+)/);
            const lines = (data.blocks || []).flatMap(block => block.paragraphs.flatMap(p => p.lines));
            console.log(JSON.stringify({width: Number(page[1]), height: Number(page[2]), lines}));
        }
    } finally { await worker.terminate(); }
})().catch(err => { console.error(err); process.exit(1); });
