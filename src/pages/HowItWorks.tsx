import { Camera, Cpu, Activity, FileCheck } from 'lucide-react';

export default function HowItWorks() {
  return (
    <div className="max-w-4xl mx-auto px-4 py-16">
      <div className="text-center mb-16">
        <h1 className="text-4xl font-extrabold text-slate-900 mb-4">How AgriGrade AI Works</h1>
        <p className="text-xl text-slate-600 max-w-2xl mx-auto">
          Understanding the dual-provider computer vision and scoring pipeline behind AgriGrade's
          produce quality inspection.
        </p>
      </div>

      <div className="relative">
        <div className="absolute left-1/2 -ml-0.5 w-1 h-full bg-slate-100 hidden md:block"></div>

        <div className="space-y-12">
          {/* Step 1 */}
          <div className="relative flex flex-col md:flex-row items-center justify-between">
            <div className="md:w-5/12 text-center md:text-right mb-6 md:mb-0">
              <h3 className="text-2xl font-bold text-slate-900 mb-2">Image Acquisition & Validation</h3>
              <p className="text-slate-600 leading-relaxed">
                Upload a JPG, PNG, or WEBP photo or capture directly from your device camera. Both
                the browser and Express API validate file format, image integrity, and the 10 MB
                size limit before sending the image for analysis.
              </p>
            </div>
            <div className="md:w-2/12 flex justify-center z-10">
              <div className="w-16 h-16 rounded-full bg-emerald-100 border-4 border-white shadow-lg flex items-center justify-center text-emerald-600">
                <Camera className="w-8 h-8" />
              </div>
            </div>
            <div className="md:w-5/12"></div>
          </div>

          {/* Step 2 */}
          <div className="relative flex flex-col md:flex-row items-center justify-between md:flex-row-reverse">
            <div className="md:w-5/12 text-center md:text-left mb-6 md:mb-0">
              <h3 className="text-2xl font-bold text-slate-900 mb-2">Detection & Segmentation</h3>
              <p className="text-slate-600 leading-relaxed">
                Depending on server configuration, images are analyzed either by Google Gemini
                Vision (multi-produce) or by our custom Python FastAPI pipeline using YOLO11
                segmentation for apples to isolate the fruit mask and estimate relative defect area.
              </p>
            </div>
            <div className="md:w-2/12 flex justify-center z-10">
              <div className="w-16 h-16 rounded-full bg-emerald-600 border-4 border-white shadow-lg flex items-center justify-center text-white">
                <Cpu className="w-8 h-8" />
              </div>
            </div>
            <div className="md:w-5/12"></div>
          </div>

          {/* Step 3 */}
          <div className="relative flex flex-col md:flex-row items-center justify-between">
            <div className="md:w-5/12 text-center md:text-right mb-6 md:mb-0">
              <h3 className="text-2xl font-bold text-slate-900 mb-2">Freshness & Defect Analysis</h3>
              <p className="text-slate-600 leading-relaxed">
                In the custom Apple ML pipeline, an EfficientNet-B0 classifier evaluates freshness
                (fresh, ripe, overripe, decayed) while YOLO11 detects rot, mold, bruises, dark
                spots, cuts, cracks, discoloration, and pest damage.
              </p>
            </div>
            <div className="md:w-2/12 flex justify-center z-10">
              <div className="w-16 h-16 rounded-full bg-emerald-100 border-4 border-white shadow-lg flex items-center justify-center text-emerald-600">
                <Activity className="w-8 h-8" />
              </div>
            </div>
            <div className="md:w-5/12"></div>
          </div>

          {/* Step 4 */}
          <div className="relative flex flex-col md:flex-row items-center justify-between md:flex-row-reverse">
            <div className="md:w-5/12 text-center md:text-left">
              <h3 className="text-2xl font-bold text-slate-900 mb-2">Scoring, History & Analytics</h3>
              <p className="text-slate-600 leading-relaxed">
                An explainable scoring engine calculates a 0–100 Quality Score with strict penalties
                for rot and mold, assigns a Grade (A, B, C, D, or Reject), saves the inspection to
                History, and updates the live Dashboard.
              </p>
            </div>
            <div className="md:w-2/12 flex justify-center z-10">
              <div className="w-16 h-16 rounded-full bg-emerald-600 border-4 border-white shadow-lg flex items-center justify-center text-white">
                <FileCheck className="w-8 h-8" />
              </div>
            </div>
            <div className="md:w-5/12"></div>
          </div>
        </div>
      </div>

      <div className="mt-24 bg-slate-50 rounded-3xl p-8 md:p-12 text-center border border-slate-100">
        <h2 className="text-3xl font-bold text-slate-900 mb-4">Core Technologies</h2>
        <div className="flex flex-wrap justify-center gap-3">
          {[
            'React + TypeScript',
            'Express API',
            'Google Gemini Vision',
            'FastAPI',
            'PyTorch (EfficientNet-B0)',
            'Ultralytics YOLO11 Segmentation',
            'OpenCV / Pillow',
            'Recharts Analytics',
          ].map((tech) => (
            <span
              key={tech}
              className="px-4 py-2 bg-white border border-slate-200 text-slate-700 rounded-full font-medium shadow-sm"
            >
              {tech}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
