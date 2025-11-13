const MODEL_URL = "https://teachablemachine.withgoogle.com/models/sgRoHVpkh/";

let model, webcam, ctx;
let isModelLoaded = false;
let leftArm, rightArm;
let maxPredictions;

async function init() {
    const statusEl = document.getElementById('status');
    
    try {
        statusEl.textContent = '🤖 Cargando modelo de IA...';
        await loadModel();
        
        statusEl.textContent = '📹 Solicitando acceso a la cámara...';
        await setupWebcam();
        
        statusEl.textContent = '✅ Sistema activo - ¡Mueve tus manos!';
        
        leftArm = document.querySelector('.left-arm');
        rightArm = document.querySelector('.right-arm');
        
        loop();
        
    } catch (error) {
        console.error('Error:', error);
        statusEl.textContent = '❌ Error: ' + error.message;
    }
}

async function loadModel() {
    const modelURL = MODEL_URL + "model.json";
    const metadataURL = MODEL_URL + "metadata.json";
    
    model = await tmPose.load(modelURL, metadataURL);
    maxPredictions = model.getTotalClasses();
    isModelLoaded = true;
    console.log('✓ Modelo cargado:', maxPredictions, 'clases');
}

async function setupWebcam() {
    const size = 500;
    const flip = true;
    webcam = new tmPose.Webcam(size, 375, flip);
    
    await webcam.setup();
    await webcam.play();
    
    const canvas = document.getElementById('canvas');
    canvas.width = size;
    canvas.height = 375;
    ctx = canvas.getContext('2d');
    
    console.log('✓ Cámara iniciada');
}

async function loop() {
    if (!isModelLoaded || !webcam) return;
    
    webcam.update();
    await predict();
    window.requestAnimationFrame(loop);
}

async function predict() {
    try {
        const { pose, posenetOutput } = await model.estimatePose(webcam.canvas);
        
        ctx.drawImage(webcam.canvas, 0, 0);
        
        if (pose) {
            drawPose(pose);
        }
        
        if (posenetOutput) {
            const predictions = await model.predict(posenetOutput);
            
            let maxProb = 0;
            let maxClass = "";
            
            for (let i = 0; i < maxPredictions; i++) {
                const prob = predictions[i].probability;
                if (prob > maxProb) {
                    maxProb = prob;
                    maxClass = predictions[i].className;
                }
            }
            
            if (maxProb > 0.75) {
                updateRobot(maxClass);
                document.getElementById('prediction').textContent = 
                    `${maxClass} - ${(maxProb * 100).toFixed(0)}%`;
            }
        }
        
    } catch (error) {
        console.error('Error en predicción:', error);
    }
}

function updateRobot(className) {
    leftArm.classList.remove('up');
    rightArm.classList.remove('up');
    
    const lower = className.toLowerCase();
    
    if (lower.includes('izquierda')) {
        leftArm.classList.add('up');
    } else if (lower.includes('derecha')) {
        rightArm.classList.add('up');
    } else if (lower.includes('ambas')) {
        leftArm.classList.add('up');
        rightArm.classList.add('up');
    }
}

function drawPose(pose) {
    if (pose.keypoints) {
        const minConfidence = 0.5;
        
        for (let keypoint of pose.keypoints) {
            if (keypoint.score > minConfidence) {
                ctx.beginPath();
                ctx.arc(keypoint.position.x, keypoint.position.y, 6, 0, 2 * Math.PI);
                ctx.fillStyle = '#00ff00';
                ctx.fill();
                ctx.strokeStyle = '#ffffff';
                ctx.lineWidth = 2;
                ctx.stroke();
            }
        }
        
        const adjacentPairs = [
            [5, 7], [7, 9], [6, 8], [8, 10],
            [5, 6], [5, 11], [6, 12], [11, 12],
            [11, 13], [13, 15], [12, 14], [14, 16]
        ];
        
        for (let pair of adjacentPairs) {
            const [i, j] = pair;
            const kp1 = pose.keypoints[i];
            const kp2 = pose.keypoints[j];
            
            if (kp1.score > minConfidence && kp2.score > minConfidence) {
                ctx.beginPath();
                ctx.moveTo(kp1.position.x, kp1.position.y);
                ctx.lineTo(kp2.position.x, kp2.position.y);
                ctx.strokeStyle = '#ff00ff';
                ctx.lineWidth = 3;
                ctx.stroke();
            }
        }
    }
}

window.addEventListener('load', init);
