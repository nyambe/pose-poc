'use client'

import { useEffect, useRef, useState } from 'react'

// Keypoint connections for stick figure
const CONNECTIONS: [string, string][] = [
  ['left_ear', 'left_eye'],
  ['left_eye', 'nose'],
  ['nose', 'right_eye'],
  ['right_eye', 'right_ear'],
  ['left_shoulder', 'right_shoulder'],
  ['left_shoulder', 'left_elbow'],
  ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'],
  ['right_elbow', 'right_wrist'],
  ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'],
  ['left_hip', 'right_hip'],
  ['left_hip', 'left_knee'],
  ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'],
  ['right_knee', 'right_ankle'],
]

interface Keypoint {
  x: number
  y: number
  score?: number
  name?: string
}

export default function PoseDetectionPage() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [isActive, setIsActive] = useState(true)
  const [inactiveSeconds, setInactiveSeconds] = useState(0)
  
  const lastKeypointsRef = useRef<Keypoint[]>([])
  const inactiveTimerRef = useRef<number>(0)
  const smoothedKeypointsRef = useRef<Map<string, Keypoint>>(new Map())

  // Smoothing factor: 0 = no smoothing, 1 = max smoothing (0.7 is a good balance)
  const SMOOTHING_FACTOR = 0.7

  useEffect(() => {
    let detector: any = null
    let animationId: number
    let isRunning = true

    async function init() {
      try {
        console.log('🚀 Starting initialization...')

        // Dynamic imports for TensorFlow.js
        const tf = await import('@tensorflow/tfjs-core')
        console.log('✅ tfjs-core loaded')

        const wasmBackend = await import('@tensorflow/tfjs-backend-wasm')
        console.log('✅ tfjs-backend-wasm loaded')

        // Set WASM path to CDN (required for WASM files to load)
        wasmBackend.setWasmPaths('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/')
        console.log('✅ WASM paths set to CDN')

        const poseDetection = await import('@tensorflow-models/pose-detection')
        console.log('✅ pose-detection loaded')

        // Set WASM backend for better performance
        await tf.setBackend('wasm')
        await tf.ready()

        console.log('✅ TensorFlow.js ready with backend:', tf.getBackend())

        // Get camera access
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, facingMode: 'user' }
        })
        
        if (videoRef.current) {
          videoRef.current.srcObject = stream
          await videoRef.current.play()
        }

        // Create MoveNet detector (lightweight and fast)
        detector = await poseDetection.createDetector(
          poseDetection.SupportedModels.MoveNet,
          {
            modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
          }
        )
        
        console.log('✅ Pose detector ready')
        setIsLoading(false)

        // Detection loop
        async function detect() {
          if (!isRunning || !videoRef.current || !canvasRef.current || !detector) {
            return
          }

          const video = videoRef.current
          const canvas = canvasRef.current
          const ctx = canvas.getContext('2d')!

          // Make sure canvas matches video size
          canvas.width = video.videoWidth
          canvas.height = video.videoHeight

          try {
            const poses = await detector.estimatePoses(video)

            // Clear canvas
            ctx.fillStyle = '#1a1a2e'
            ctx.fillRect(0, 0, canvas.width, canvas.height)

            if (poses.length > 0 && poses[0].keypoints) {
              const keypoints = poses[0].keypoints

              // Log first detection
              if (!lastKeypointsRef.current.length) {
                console.log('🎯 First pose detected! Keypoints:', keypoints.length)
              }

              // Check activity with RAW keypoints (need actual movement)
              checkActivity(keypoints)

              // Draw with SMOOTHED keypoints (for visual stability)
              const smoothedKeypoints = smoothKeypoints(keypoints)
              drawStickFigure(ctx, smoothedKeypoints, canvas.width, canvas.height)
            } else {
              // Log if no pose detected (only occasionally to avoid spam)
              if (Math.random() < 0.01) {
                console.log('⚠️ No pose detected in frame')
              }
            }
          } catch (e) {
            console.error('Detection error:', e)
          }

          animationId = requestAnimationFrame(detect)
        }

        detect()
      } catch (err: any) {
        console.error('Init error:', err)
        setError(err.message || 'Failed to initialize')
        setIsLoading(false)
      }
    }

    function smoothKeypoints(keypoints: Keypoint[]): Keypoint[] {
      return keypoints.map(kp => {
        if (!kp.name || (kp.score || 0) < 0.3) return kp

        const prev = smoothedKeypointsRef.current.get(kp.name)
        if (prev) {
          // Exponential moving average
          const smoothedX = prev.x * SMOOTHING_FACTOR + kp.x * (1 - SMOOTHING_FACTOR)
          const smoothedY = prev.y * SMOOTHING_FACTOR + kp.y * (1 - SMOOTHING_FACTOR)
          const smoothed = { ...kp, x: smoothedX, y: smoothedY }
          smoothedKeypointsRef.current.set(kp.name, smoothed)
          return smoothed
        } else {
          smoothedKeypointsRef.current.set(kp.name, kp)
          return kp
        }
      })
    }

    function checkActivity(keypoints: Keypoint[]) {
      const validKeypoints = keypoints.filter(kp => (kp.score || 0) > 0.3)
      
      if (lastKeypointsRef.current.length > 0) {
        // Calculate total movement
        let totalMovement = 0
        
        validKeypoints.forEach(kp => {
          const lastKp = lastKeypointsRef.current.find(l => l.name === kp.name)
          if (lastKp) {
            const dx = kp.x - lastKp.x
            const dy = kp.y - lastKp.y
            totalMovement += Math.sqrt(dx * dx + dy * dy)
          }
        })

        const isMoving = totalMovement > 15 // Threshold for movement
        
        if (isMoving) {
          inactiveTimerRef.current = 0
          setIsActive(true)
          setInactiveSeconds(0)
        } else {
          inactiveTimerRef.current += 1/30 // ~30fps
          const seconds = Math.floor(inactiveTimerRef.current)
          setInactiveSeconds(seconds)
          if (seconds >= 5) {
            setIsActive(false)
          }
        }
      }
      
      lastKeypointsRef.current = validKeypoints.map(kp => ({...kp}))
    }

    function drawStickFigure(
      ctx: CanvasRenderingContext2D, 
      keypoints: Keypoint[],
      width: number,
      height: number
    ) {
      const keypointMap = new Map<string, Keypoint>()
      keypoints.forEach(kp => {
        if (kp.name) keypointMap.set(kp.name, kp)
      })

      // Draw connections (bones)
      ctx.strokeStyle = '#00d9ff'
      ctx.lineWidth = 4
      ctx.lineCap = 'round'

      CONNECTIONS.forEach(([from, to]) => {
        const fromKp = keypointMap.get(from)
        const toKp = keypointMap.get(to)
        
        if (fromKp && toKp && (fromKp.score || 0) > 0.3 && (toKp.score || 0) > 0.3) {
          ctx.beginPath()
          ctx.moveTo(fromKp.x, fromKp.y)
          ctx.lineTo(toKp.x, toKp.y)
          ctx.stroke()
        }
      })

      // Draw joints
      keypoints.forEach(kp => {
        if ((kp.score || 0) > 0.3) {
          ctx.beginPath()
          ctx.arc(kp.x, kp.y, 6, 0, 2 * Math.PI)
          ctx.fillStyle = '#ff6b6b'
          ctx.fill()
          ctx.strokeStyle = '#fff'
          ctx.lineWidth = 2
          ctx.stroke()
        }
      })

      // Draw head circle
      const nose = keypointMap.get('nose')
      const leftEye = keypointMap.get('left_eye')
      const rightEye = keypointMap.get('right_eye')
      
      if (nose && (nose.score || 0) > 0.3) {
        const headRadius = leftEye && rightEye 
          ? Math.abs(leftEye.x - rightEye.x) * 1.5 
          : 30
        
        ctx.beginPath()
        ctx.arc(nose.x, nose.y - headRadius * 0.3, headRadius, 0, 2 * Math.PI)
        ctx.strokeStyle = '#00d9ff'
        ctx.lineWidth = 4
        ctx.stroke()
      }
    }

    init()

    return () => {
      isRunning = false
      if (animationId) cancelAnimationFrame(animationId)
      if (videoRef.current?.srcObject) {
        const tracks = (videoRef.current.srcObject as MediaStream).getTracks()
        tracks.forEach(track => track.stop())
      }
    }
  }, [])

  return (
    <div style={{ 
      minHeight: '100vh', 
      background: '#0f0f1a', 
      color: 'white',
      fontFamily: 'system-ui, sans-serif',
      padding: '20px'
    }}>
      <h1 style={{ textAlign: 'center', marginBottom: '10px' }}>
        🦴 Pose Detection POC
      </h1>
      <p style={{ textAlign: 'center', color: '#888', marginBottom: '20px' }}>
        Powered by TensorFlow.js + WASM
      </p>

      {/* Activity Status */}
      <div style={{ 
        textAlign: 'center', 
        marginBottom: '20px',
        padding: '15px',
        borderRadius: '10px',
        background: isActive ? '#1a4d1a' : '#4d1a1a',
        maxWidth: '640px',
        margin: '0 auto 20px'
      }}>
        {isActive ? (
          <span style={{ fontSize: '18px' }}>✅ Activo - ¡Sigue moviéndote!</span>
        ) : (
          <span style={{ fontSize: '18px' }}>
            ⚠️ ¡Inactivo por {inactiveSeconds} segundos! ¡Muévete!
          </span>
        )}
        {!isActive && inactiveSeconds < 10 && (
          <div style={{ marginTop: '10px', fontSize: '14px', color: '#ffaa00' }}>
            Te quedaste quieto más de 5 segundos
          </div>
        )}
      </div>

      {/* Loading/Error states */}
      {isLoading && (
        <div style={{ textAlign: 'center', padding: '40px' }}>
          <div style={{ fontSize: '24px', marginBottom: '10px' }}>⏳</div>
          <p>Cargando modelo WASM...</p>
          <p style={{ fontSize: '12px', color: '#666' }}>
            Primera carga puede tomar unos segundos
          </p>
        </div>
      )}
      
      {error && (
        <div style={{ 
          textAlign: 'center', 
          padding: '20px', 
          background: '#4d1a1a',
          borderRadius: '10px',
          maxWidth: '640px',
          margin: '0 auto'
        }}>
          <p>❌ Error: {error}</p>
          <p style={{ fontSize: '12px', color: '#888', marginTop: '10px' }}>
            Asegúrate de dar permisos de cámara
          </p>
        </div>
      )}

      {/* Video and Canvas */}
      <div style={{ 
        display: 'flex', 
        justifyContent: 'center', 
        gap: '20px',
        flexWrap: 'wrap'
      }}>
        {/* Hidden video (source) */}
        <div style={{ position: 'relative' }}>
          <p style={{ textAlign: 'center', marginBottom: '10px', color: '#888' }}>
            📹 Cámara
          </p>
          <video
            ref={videoRef}
            style={{
              width: '320px',
              height: '240px',
              borderRadius: '10px',
              background: '#000',
              transform: 'scaleX(-1)' // Mirror
            }}
            playsInline
            muted
          />
        </div>

        {/* Stick figure canvas */}
        <div>
          <p style={{ textAlign: 'center', marginBottom: '10px', color: '#888' }}>
            🦴 Stick Figure (WASM)
          </p>
          <canvas
            ref={canvasRef}
            style={{
              width: '320px',
              height: '240px',
              borderRadius: '10px',
              background: '#1a1a2e',
              transform: 'scaleX(-1)' // Mirror
            }}
          />
        </div>
      </div>

      {/* Info */}
      <div style={{ 
        maxWidth: '640px', 
        margin: '30px auto', 
        padding: '20px',
        background: '#1a1a2e',
        borderRadius: '10px',
        fontSize: '14px'
      }}>
        <h3 style={{ marginBottom: '10px' }}>ℹ️ Cómo funciona:</h3>
        <ul style={{ lineHeight: '1.8', color: '#aaa' }}>
          <li><strong>TensorFlow.js</strong> con backend <strong>WASM</strong> para performance</li>
          <li><strong>MoveNet Lightning</strong> - modelo ligero (~10ms por frame)</li>
          <li>Detecta <strong>17 keypoints</strong> del cuerpo</li>
          <li>Detección de <strong>inactividad</strong> después de 5 segundos</li>
          <li>Todo corre en tu <strong>browser</strong> - nada se envía a servidores</li>
        </ul>
      </div>
    </div>
  )
}
