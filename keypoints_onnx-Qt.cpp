// ============================================================================
//  📟 Makers - Face Landmark Detection
//  EfficientNetB0 Keypoints Detection - Qt (ONNX)
//
//  Qt 6 (Widgets) + ONNX Runtime + OpenCV
//  Model : EfficientNetB0 keypoints regressor exported to ONNX
//          input  [1,512,512,3] (NHWC, RGB, /255)  -- NCHW is auto-detected too
//          output [1, 2*K] or [1, K, 2], normalized (x,y) in 0..1  (K = 106)
//
//  Modes : Image | Video | Webcam | Folder (random 4 -> 2x2 grid)
//  All application logic lives in this single file.
// ============================================================================
#ifdef _WIN32
#define NOMINMAX
#endif

// NOTE: ORT / OpenCV first, Qt after (avoids macro clashes).
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <QtCore>
#include <QtGui>
#include <QtWidgets>

#if defined(_WIN32) && defined(NDEBUG)
#include <windows.h>          // only for FreeConsole() in Release builds
#endif

// ============================================================================
//  Theme (cute candy style sheet)
// ============================================================================
static const char* kStyle = R"QSS(
QWidget { color:#f3eeff; font-family:"Segoe UI","Inter","Noto Sans",sans-serif; font-size:13px; }
QMainWindow, QWidget#root { background:#150f2e; }
QLabel { background:transparent; }

QFrame#header {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #ff5fa2, stop:0.5 #8c6bff, stop:1 #22d3ee);
    border-radius:22px;
}
QLabel#appTitle { font-size:25px; font-weight:800; color:white; }
QLabel#appSub   { font-size:12px; color:rgba(255,255,255,0.92); letter-spacing:1px; }
QLabel#chip     { background:rgba(0,0,0,0.26); border-radius:14px; padding:7px 16px; color:white; font-weight:600; }

QFrame#card, QFrame#toolbar { background:#20184a; border:1px solid #3b2f78; border-radius:18px; }
QLabel#cardTitle  { font-size:11px; font-weight:800; color:#b9a8ff; letter-spacing:2px; }
QLabel#muted      { color:#a99ed6; }
QLabel#valueBadge { background:#2d2362; border-radius:9px; padding:2px 10px; color:#ffd93d; font-weight:700; }
QLabel#statusChip { background:#2a2060; border-radius:10px; padding:3px 10px; color:#e3dcff; font-weight:600; }
QLabel#bigCount   { font-size:46px; font-weight:900; color:#ff7ab8; }

QPushButton {
    background:#2d2362; border:1px solid #433785; border-radius:12px;
    padding:8px 16px; font-weight:700; color:#f3eeff;
}
QPushButton:hover   { background:#3a2e7c; }
QPushButton:pressed { background:#241b52; }
QPushButton[role="primary"] { background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #8c6bff, stop:1 #ff5fa2); border:none; color:white; }
QPushButton[role="primary"]:hover { background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #a285ff, stop:1 #ff7ab8); }
QPushButton[role="success"] { background:#2ee6a6; border:none; color:#052b20; }
QPushButton[role="success"]:hover { background:#55f0bb; }
QPushButton[role="warn"]    { background:#ffb02e; border:none; color:#2b1a00; }
QPushButton[role="warn"]:hover { background:#ffc455; }
QPushButton[role="danger"]  { background:#ff5c7a; border:none; color:white; }
QPushButton[role="danger"]:hover { background:#ff7d95; }
QPushButton[role="info"]    { background:#35c4ff; border:none; color:#02293a; }
QPushButton[role="info"]:hover { background:#63d3ff; }
QPushButton[role="glass"]   { background:rgba(255,255,255,0.22); border:1px solid rgba(255,255,255,0.5); color:white; }
QPushButton[role="glass"]:hover { background:rgba(255,255,255,0.34); }
QPushButton[role="chip"] {
    background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.22);
    border-radius:16px; padding:5px 14px; color:#efe9ff; font-weight:700;
}
QPushButton[role="chip"]:hover   { background:rgba(255,255,255,0.20); }
QPushButton[role="chip"]:checked {
    background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #ff5fa2, stop:1 #8c6bff);
    border:1px solid white; color:white;
}
QPushButton:disabled, QPushButton[role]:disabled { background:#241c52; border:1px solid #2f2668; color:#6f66a3; }

QFrame#floatBar {
    background:rgba(24,17,56,0.86); border:1px solid rgba(255,255,255,0.22); border-radius:24px;
}
QLabel#floatLbl { color:#d9ceff; font-weight:700; }

QTabWidget::pane { border:none; }
QTabBar::tab {
    background:#20184a; color:#a99ed6; padding:11px 26px; margin-right:8px;
    border-radius:13px; font-weight:800; font-size:14px;
}
QTabBar::tab:hover:!selected { background:#2c2266; color:#f3eeff; }
QTabBar::tab:selected {
    background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #ff5fa2, stop:1 #8c6bff); color:white;
}

QSlider::groove:horizontal { height:7px; background:#33296f; border-radius:3px; }
QSlider::sub-page:horizontal { background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #ff5fa2, stop:1 #ffd93d); border-radius:3px; }
QSlider::handle:horizontal { background:white; width:14px; height:14px; margin:-7px 0; border-radius:10px; border:3px solid #ff5fa2; }
QSlider::handle:horizontal:hover { border-color:#22d3ee; }

QCheckBox { spacing:8px; color:#d4cbf5; }
QCheckBox::indicator { width:18px; height:18px; border-radius:6px; border:2px solid #5446a3; background:#1a1340; }
QCheckBox::indicator:checked { background:#ff5fa2; border-color:#ff5fa2; }

QStatusBar { background:#100b26; color:#c4b9ee; border-top:1px solid #2c2260; }
QStatusBar::item { border:none; }
QToolTip { background:#2d2362; color:white; border:1px solid #5446a3; padding:6px; }
QMessageBox, QDialog { background:#20184a; }
)QSS";

// ============================================================================
//  Drawing options (shared with the worker threads -> atomics)
// ============================================================================
struct DrawOpts {
    std::atomic<int>      radius{ 4 };          // dot_radius = 4
    std::atomic<int>      mode{ 0 };            // 0 = one color, 1 = rainbow, 2 = confetti
    std::atomic<unsigned> rgb{ 0x00FFFFu };     // default: cyan
    std::atomic<int>      ver{ 0 };             // bumps on every change (lets paused streams redraw)
    QColor solid() const
    {
        const unsigned v = rgb.load();
        return QColor(int((v >> 16) & 255), int((v >> 8) & 255), int(v & 255));
    }
};

using Landmarks = std::vector<QPointF>;          // normalized (0..1) points

// ============================================================================
//  Small helpers
// ============================================================================
static cv::Mat loadMat(const QString& path)   // unicode-safe image loading
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return {};
    QByteArray b = f.readAll();
    if (b.isEmpty()) return {};
    cv::Mat raw(1, b.size(), CV_8UC1, b.data());
    return cv::imdecode(raw, cv::IMREAD_COLOR);
}

static bool openCamera(cv::VideoCapture& c, int index)
{
#ifdef _WIN32
    return c.open(index, cv::CAP_DSHOW) && c.isOpened();
#else
    return c.open(index) && c.isOpened();
#endif
}

static QStringList collectImages(const QString& dir)
{
    static const QSet<QString> ok = { "jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "jfif" };
    QStringList out;
    QDirIterator it(dir, QDir::Files);
    while (it.hasNext()) {
        const QString p = it.next();
        if (ok.contains(QFileInfo(p).suffix().toLower())) out << p;
    }
    out.sort();
    return out;
}

// ============================================================================
//  Keypoints model (ONNX Runtime)
// ============================================================================
class Detector {
public:
    bool loaded() const { return session_ != nullptr; }
    const QString& modelName() const { return modelName_; }
    const QString& provider() const { return provider_; }
    int inW() const { return inW_; }
    int inH() const { return inH_; }
    int numPoints() const { return nk_.load(); }
    bool isNchw() const { return nchw_; }

    // Try CUDA first when requested; if it is unavailable / fails, silently fall back to CPU.
    bool load(const QString& path, bool useGpu, QString& err)
    {
        bool cudaAvail = false;
        try {
            for (const std::string& pr : Ort::GetAvailableProviders())
                if (pr == "CUDAExecutionProvider") cudaAvail = true;
        }
        catch (...) {}

        std::vector<bool> plan;                       // true = CUDA attempt, false = CPU attempt
        if (useGpu && cudaAvail) plan.push_back(true);
        plan.push_back(false);

        QString lastErr;
        for (bool cuda : plan) {
            try {
                loadWith(path, cuda);
                if (cuda)         provider_ = "CUDA GPU";
                else if (useGpu)  provider_ = cudaAvail ? "CPU (GPU failed, fell back)" : "CPU (no CUDA in this ORT build)";
                else              provider_ = "CPU";
                return true;
            }
            catch (const std::exception& e) {
                lastErr = QString::fromUtf8(e.what());
                std::lock_guard<std::mutex> lk(mtx_);
                session_.reset();
            }
        }
        err = lastErr;
        return false;
    }

    // Returns normalized (0..1) keypoints relative to the ORIGINAL image.
    Landmarks forward(const cv::Mat& bgr)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!session_) throw std::runtime_error("No model loaded.");

        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(inW_, inH_), 0, 0, cv::INTER_LINEAR);   // plain stretch (as in the CLI draft)

        cv::Mat blob;
        std::array<int64_t, 4> dims;
        if (nchw_) {
            blob = cv::dnn::blobFromImage(resized, 1.0 / 255.0, cv::Size(), cv::Scalar(), true, false, CV_32F);
            dims = { 1, 3, inH_, inW_ };
        }
        else {
            cv::Mat rgb;
            cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
            rgb.convertTo(blob, CV_32F, 1.0 / 255.0);                              // HWC float, contiguous
            dims = { 1, inH_, inW_, 3 };
        }

        Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value in = Ort::Value::CreateTensor<float>(mi, reinterpret_cast<float*>(blob.data),
            blob.total() * blob.channels(), dims.data(), dims.size());
        const char* inN[] = { inName_.c_str() };
        const char* outN[] = { outName_.c_str() };
        auto outs = session_->Run(Ort::RunOptions{ nullptr }, inN, &in, 1, outN, 1);

        auto info = outs[0].GetTensorTypeAndShapeInfo();
        const size_t n = info.GetElementCount();
        if (n < 2) throw std::runtime_error("Unexpected model output (need at least one x,y pair).");
        const float* d = outs[0].GetTensorData<float>();
        const int nk = int(n / 2);
        nk_ = nk;

        Landmarks pts;
        pts.reserve(nk);
        for (int i = 0; i < nk; ++i) pts.emplace_back(double(d[2 * i]), double(d[2 * i + 1]));
        return pts;
    }

private:
    void loadWith(const QString& path, bool cuda)     // throws on any failure
    {
        Ort::SessionOptions so;
        const int hw = int(std::thread::hardware_concurrency());
        so.SetIntraOpNumThreads(std::max(1, hw / 2));
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cuda) {
            OrtCUDAProviderOptions opt{};
            opt.device_id = 0;
            so.AppendExecutionProvider_CUDA(opt);     // throws if CUDA provider cannot be loaded
        }
#ifdef _WIN32
        std::wstring mp = path.toStdWString();
#else
        std::string mp = path.toStdString();
#endif
        auto sess = std::make_unique<Ort::Session>(env_, mp.c_str(), so);
        Ort::AllocatorWithDefaultOptions alloc;

        std::string inName = sess->GetInputNameAllocated(0, alloc).get();
        std::string outName = sess->GetOutputNameAllocated(0, alloc).get();

        int iw = 512, ih = 512;
        bool nchw = false;
        Ort::TypeInfo ti = sess->GetInputTypeInfo(0);
        auto tsi = ti.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> ish = tsi.GetShape();
        if (ish.size() == 4) {
            if (ish[1] == 3 && ish[3] != 3) {                 // [1,3,H,W]
                nchw = true;
                if (ish[2] > 0) ih = int(ish[2]);
                if (ish[3] > 0) iw = int(ish[3]);
            }
            else {                                            // [1,H,W,3]
                if (ish[1] > 0) ih = int(ish[1]);
                if (ish[2] > 0) iw = int(ish[2]);
            }
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            session_ = std::move(sess);
            inName_ = inName; outName_ = outName;
            inW_ = iw; inH_ = ih; nchw_ = nchw;
            modelName_ = QFileInfo(path).fileName();
            nk_ = 0;
        }
        cv::Mat dummy(inH_, inW_, CV_8UC3, cv::Scalar(114, 114, 114));   // warm-up (also catches CUDA/cuDNN errors)
        forward(dummy);
    }

    Ort::Env env_{ ORT_LOGGING_LEVEL_WARNING, "MakersKeypoints" };
    std::unique_ptr<Ort::Session> session_;
    std::string inName_, outName_;
    int inW_ = 512, inH_ = 512;
    bool nchw_ = false;
    std::atomic<int> nk_{ 0 };
    QString modelName_, provider_ = "CPU";
    std::mutex mtx_;
};

// ============================================================================
//  Drawing: landmark dots (3 color styles) + FPS badge (QPainter -> anti-aliased)
// ============================================================================
static QImage annotate(const cv::Mat& bgr, const Landmarks& pts, const DrawOpts& o, double fps = -1.0)
{
    QImage tmp(bgr.data, bgr.cols, bgr.rows, int(bgr.step), QImage::Format_BGR888);
    QImage img = tmp.convertToFormat(QImage::Format_RGB32);          // deep copy
    QPainter p(&img);
    p.setRenderHints(QPainter::Antialiasing | QPainter::TextAntialiasing);

    const double s = std::max(1.0, std::max(img.width(), img.height()) / 800.0);
    const double r0 = o.radius.load() * s;
    const int mode = o.mode.load();
    const QColor solid = o.solid();
    const int n = int(pts.size());

    static const QColor candy[8] = {
        QColor("#ff5fa2"), QColor("#ffd93d"), QColor("#2ee6a6"), QColor("#35c4ff"),
        QColor("#a66bff"), QColor("#ff9f43"), QColor("#7cff6b"), QColor("#ff6b6b") };

    for (int i = 0; i < n; ++i) {
        const QPointF c(pts[i].x() * img.width(), pts[i].y() * img.height());
        if (mode == 0) {                                              // one color
            p.setPen(QPen(QColor(0, 0, 0, 120), 1.2 * s));
            p.setBrush(solid);
            p.drawEllipse(c, r0, r0);
        }
        else if (mode == 1) {                                         // rainbow along the index order
            const QColor col = QColor::fromHsv(int(359.0 * i / std::max(1, n)), 225, 255);
            p.setPen(QPen(QColor(0, 0, 0, 110), 1.2 * s));
            p.setBrush(col);
            p.drawEllipse(c, r0, r0);
        }
        else {                                                        // confetti: candy palette + glow + white ring
            const QColor col = candy[i % 8];
            const double r = (i % 5 == 0) ? r0 * 1.45 : r0;
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 70));
            p.drawEllipse(c, r * 1.9, r * 1.9);
            p.setPen(QPen(Qt::white, 1.4 * s));
            p.setBrush(col);
            p.drawEllipse(c, r, r);
        }
    }

    if (fps >= 0.0) {
        QFont f2("Segoe UI");
        f2.setBold(true);
        f2.setPixelSize(int(19 * s));
        p.setFont(f2);
        const QString t = fps > 0.0 ? QString("FPS  %1").arg(fps, 0, 'f', 1) : QString("FPS  --");
        const QFontMetrics fm2(f2);
        const QRectF br(12 * s, 12 * s, fm2.horizontalAdvance(t) + 24 * s, fm2.height() + 12 * s);
        p.setPen(QPen(QColor(255, 122, 184, 220), 1.5 * s));
        p.setBrush(QColor(21, 15, 46, 210));
        p.drawRoundedRect(br, 10 * s, 10 * s);
        p.setPen(QColor("#ffd93d"));
        p.drawText(br, Qt::AlignCenter, t);
    }
    p.end();
    return img;
}

// ============================================================================
//  Image view widget (smooth, aspect-preserving, HiDPI-sharp)
// ============================================================================
class ImageView : public QWidget {
public:
    ImageView(QString icon, QString hint, QWidget* parent = nullptr)
        : QWidget(parent), icon_(std::move(icon)), hint_(std::move(hint))
    {
        setMinimumSize(160, 120);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    }
    void setImage(const QImage& i) { img_ = i; cache_ = QPixmap(); update(); }
    void clearImage() { img_ = QImage(); cache_ = QPixmap(); caption_.clear(); update(); }
    bool hasImage() const { return !img_.isNull(); }
    void setCaption(const QString& c) { caption_ = c; update(); }

protected:
    void resizeEvent(QResizeEvent* e) override { cache_ = QPixmap(); QWidget::resizeEvent(e); }

    void paintEvent(QPaintEvent*) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        const QRectF r = QRectF(rect()).adjusted(1, 1, -1, -1);
        QPainterPath path;
        path.addRoundedRect(r, 18, 18);
        QLinearGradient bg(r.topLeft(), r.bottomRight());
        bg.setColorAt(0, QColor("#120c2a"));
        bg.setColorAt(1, QColor("#1d1445"));
        p.fillPath(path, bg);

        if (img_.isNull()) {
            p.setPen(QPen(QColor("#4a3d94"), 1.8, Qt::DashLine));
            p.drawPath(path);
            QFont f = font();
            f.setPixelSize(std::max(28, std::min(width(), height()) / 6));
            p.setFont(f);
            p.setPen(QColor("#8a7bd6"));
            p.drawText(QRectF(r.left(), r.top(), r.width(), r.height() / 2 + 8),
                Qt::AlignHCenter | Qt::AlignBottom, icon_);
            f.setPixelSize(14);
            p.setFont(f);
            p.setPen(QColor("#a99ed6"));
            p.drawText(QRectF(r.left() + 12, r.center().y() + 18, r.width() - 24, r.height() / 2 - 18),
                Qt::AlignHCenter | Qt::AlignTop | Qt::TextWordWrap, hint_);
            return;
        }

        p.setPen(QPen(QColor("#3b2f78"), 1));
        p.drawPath(path);
        p.setClipPath(path);

        const qreal dpr = devicePixelRatioF();
        if (cache_.isNull()) {
            const QSize avail(std::max(1, int((width() - 12) * dpr)), std::max(1, int((height() - 12) * dpr)));
            cache_ = QPixmap::fromImage(img_.scaled(avail, Qt::KeepAspectRatio, Qt::SmoothTransformation));
            cache_.setDevicePixelRatio(dpr);
        }
        const QSizeF ls = QSizeF(cache_.size()) / dpr;
        p.drawPixmap(QPointF((width() - ls.width()) / 2, (height() - ls.height()) / 2), cache_);

        if (!caption_.isEmpty()) {
            QFont f = font();
            f.setPixelSize(12);
            f.setBold(true);
            p.setFont(f);
            const QFontMetrics fm(f);
            QRectF cr(12, height() - 36, fm.horizontalAdvance(caption_) + 20, 24);
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(21, 15, 46, 205));
            p.drawRoundedRect(cr, 8, 8);
            p.setPen(QColor("#f3eeff"));
            p.drawText(cr, Qt::AlignCenter, caption_);
        }
    }

private:
    QString icon_, hint_, caption_;
    QImage img_;
    QPixmap cache_;
};

// ============================================================================
//  Host that floats an overlay widget at the bottom-center of its content
// ============================================================================
class OverlayHost : public QWidget {
public:
    OverlayHost(QWidget* content, QWidget* overlay, QWidget* parent = nullptr)
        : QWidget(parent), c_(content), o_(overlay)
    {
        c_->setParent(this);
        o_->setParent(this);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setMinimumSize(c_->minimumSizeHint().expandedTo(c_->minimumSize()));
        o_->show();
        o_->raise();
    }

protected:
    void resizeEvent(QResizeEvent* e) override
    {
        QWidget::resizeEvent(e);
        c_->setGeometry(rect());
        o_->adjustSize();
        o_->move((width() - o_->width()) / 2, height() - o_->height() - 16);
        o_->raise();
    }

private:
    QWidget* c_;
    QWidget* o_;
};

// ============================================================================
//  Worker thread for video / webcam (capture + inference + drawing off the UI thread)
// ============================================================================
// NOTE: no Q_OBJECT / signals on purpose -> this single .cpp needs NO moc step.
// Results are posted to the GUI thread with QMetaObject::invokeMethod(functor, QueuedConnection).
class CaptureWorker : public QThread {
public:
    enum Source { Video, Camera };
    using FrameCb = std::function<void(const QImage&, double fps, double ms, int nPts)>;
    using FailCb = std::function<void(const QString&)>;

    CaptureWorker(Detector* d, Source s, QString path, int cam, DrawOpts* opts,
        QObject* guiContext, FrameCb onFrame, FailCb onFail)
        : QThread(nullptr), det_(d), src_(s), path_(std::move(path)), cam_(cam),
        opts_(opts), ctx_(guiContext), onFrame_(std::move(onFrame)), onFail_(std::move(onFail)) {
    }

    void requestStop() { stop_ = true; paused_ = false; }
    void setPaused(bool p) { paused_ = p; }
    void ack() { pending_ = false; }

private:
    void postFail(const QString& m)
    {
        FailCb cb = onFail_;
        QMetaObject::invokeMethod(ctx_, [cb, m] { cb(m); }, Qt::QueuedConnection);
    }
    void postFrame(const QImage& img, double fps, double ms, int n)
    {
        FrameCb cb = onFrame_;
        QMetaObject::invokeMethod(ctx_, [cb, img, fps, ms, n] { cb(img, fps, ms, n); }, Qt::QueuedConnection);
    }

protected:
    void run() override
    {
        cv::VideoCapture cap;
        bool ok = false;
        if (src_ == Video) {
            ok = cap.open(path_.toStdString());
        }
        else {
            ok = openCamera(cap, cam_);
            if (ok) { cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720); }
        }
        if (!ok) {
            postFail(src_ == Video ? QString("Could not open the video file.") : QString("Could not open camera #%1.").arg(cam_));
            return;
        }
        double srcFps = (src_ == Video) ? cap.get(cv::CAP_PROP_FPS) : 0.0;
        if (!(srcFps > 1.0 && srcFps < 241.0)) srcFps = 30.0;

        QElapsedTimer clock;  clock.start();
        qint64 lastStart = -1;
        double fps = 0.0, lastMs = 0.0;
        int misses = 0;
        cv::Mat lastFrame;
        Landmarks lastPts;
        int seenVer = opts_->ver.load();

        try {
            while (!stop_) {
                if (paused_) {
                    // redraw the frozen frame when the user changes color / radius while paused
                    const int v = opts_->ver.load();
                    if (v != seenVer && !lastFrame.empty() && !pending_.exchange(true)) {
                        seenVer = v;
                        postFrame(annotate(lastFrame, lastPts, *opts_, fps), fps, lastMs, int(lastPts.size()));
                    }
                    msleep(40); lastStart = -1; continue;
                }

                const qint64 t0 = clock.nsecsElapsed();
                cv::Mat frame;
                if (!cap.read(frame) || frame.empty()) {
                    if (src_ == Video) break;                                   // end of file
                    if (++misses > 40) { postFail("The camera stopped delivering frames."); break; }
                    msleep(20);
                    continue;
                }
                misses = 0;

                Landmarks pts = det_->forward(frame);
                lastMs = (clock.nsecsElapsed() - t0) / 1e6;

                if (lastStart >= 0) {
                    const double dt = (t0 - lastStart) / 1e9;
                    if (dt > 0) { const double inst = 1.0 / dt; fps = (fps <= 0.0) ? inst : 0.85 * fps + 0.15 * inst; }
                }
                lastStart = t0;

                lastFrame = frame;
                lastPts = pts;
                seenVer = opts_->ver.load();

                if (!pending_.exchange(true)) {                                 // drop frames if UI is behind
                    QImage img = annotate(frame, pts, *opts_, fps);
                    postFrame(img, fps, lastMs, int(pts.size()));
                }

                if (src_ == Video) {                                            // keep real-time pace
                    const double spent = (clock.nsecsElapsed() - t0) / 1e6;
                    const double target = 1000.0 / srcFps;
                    if (spent < target) msleep(ulong(target - spent));
                }
            }
        }
        catch (const std::exception& e) {
            postFail(QString("Inference error: %1").arg(e.what()));
        }
    }

private:
    Detector* det_;
    Source src_;
    QString path_;
    int cam_;
    DrawOpts* opts_;
    QObject* ctx_;
    FrameCb onFrame_;
    FailCb onFail_;
    std::atomic<bool> stop_{ false }, paused_{ false }, pending_{ false };
};

// ============================================================================
//  Loading screen
// ============================================================================
class Splash : public QWidget {
public:
    Splash()
    {
        setWindowFlags(Qt::SplashScreen | Qt::FramelessWindowHint | Qt::WindowStaysOnTopHint);
        setAttribute(Qt::WA_TranslucentBackground);
        resize(720, 440);
        if (QScreen* sc = QGuiApplication::primaryScreen())
            move(sc->availableGeometry().center() - rect().center());
        QObject::connect(&timer_, &QTimer::timeout, [this] {
            shown_ += (target_ - shown_) * 0.10 + 0.25;
            if (shown_ > target_) shown_ = target_;
            phase_ += 0.06;
            update();
            });
        timer_.start(16);
    }

    void step(int pct, const QString& msg)
    {
        target_ = pct;
        msg_ = msg;
        QElapsedTimer t;  t.start();
        while (shown_ < target_ - 0.4 && t.elapsed() < 2500) {
            QCoreApplication::processEvents();
            QThread::msleep(6);
        }
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        const QRectF r = QRectF(rect()).adjusted(26, 26, -26, -26);

        p.setPen(Qt::NoPen);
        for (int i = 8; i >= 1; --i) {                                   // soft shadow
            p.setBrush(QColor(0, 0, 0, 14));
            p.drawRoundedRect(r.adjusted(-i * 1.6, -i * 1.6, i * 1.6, i * 1.6), 28 + i, 28 + i);
        }
        QLinearGradient g(r.topLeft(), r.bottomRight());
        g.setColorAt(0.0, QColor("#2a1760"));
        g.setColorAt(0.55, QColor("#6a2aa8"));
        g.setColorAt(1.0, QColor("#e0488f"));
        p.setBrush(g);
        p.drawRoundedRect(r, 30, 30);

        p.save();
        p.setClipRect(r);
        p.setBrush(QColor(255, 255, 255, 16));
        p.drawEllipse(QPointF(r.right() - 50 + 14 * std::sin(phase_), r.top() + 30), 170, 170);
        p.drawEllipse(QPointF(r.left() + 30, r.bottom() - 10 + 10 * std::cos(phase_)), 120, 120);
        p.restore();

        // bobbing confetti dots (the "landmarks")
        static const QColor cols[7] = { QColor("#ffd93d"), QColor("#2ee6a6"), QColor("#35c4ff"), QColor("#ffffff"),
                                        QColor("#ff9f43"), QColor("#7cff6b"), QColor("#00ffff") };
        for (int k = 0; k < 7; ++k) {
            p.setBrush(cols[k]);
            p.drawEllipse(QPointF(r.right() - 70 - k * 34, r.top() + 52 + 12 * std::sin(phase_ * 2.0 + k)), 7, 7);
        }

        // logo badge
        const QRectF logo(r.left() + 44, r.top() + 50, 92, 92);
        QLinearGradient lg(logo.topLeft(), logo.bottomRight());
        lg.setColorAt(0, QColor("#ffd93d"));
        lg.setColorAt(1, QColor("#ff5fa2"));
        p.setBrush(lg);
        p.drawRoundedRect(logo, 26, 26);
        QFont f("Segoe UI");
        f.setPixelSize(50);
        p.setFont(f);
        p.setPen(Qt::white);
        p.drawText(logo, Qt::AlignCenter, QStringLiteral("📟"));

        // titles
        f.setPixelSize(40);  f.setBold(true);
        p.setFont(f);
        p.drawText(QRectF(logo.right() + 24, logo.top() - 4, 460, 52), Qt::AlignLeft | Qt::AlignVCenter, "Makers");
        f.setPixelSize(20);  f.setBold(false);
        p.setFont(f);
        p.setPen(QColor(255, 255, 255, 230));
        p.drawText(QRectF(logo.right() + 24, logo.top() + 48, 460, 30), Qt::AlignLeft | Qt::AlignVCenter, "Face Landmark Detection");
        f.setPixelSize(13);
        p.setFont(f);
        p.setPen(QColor(255, 255, 255, 160));
        p.drawText(QRectF(r.left() + 46, logo.bottom() + 28, 600, 24), Qt::AlignLeft | Qt::AlignVCenter,
            "EfficientNetB0 Keypoints Detection - Qt (ONNX)   ·   Qt  ·  ONNX Runtime  ·  OpenCV");

        // progress
        const QRectF track(r.left() + 46, r.bottom() - 96, r.width() - 92, 10);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(255, 255, 255, 40));
        p.drawRoundedRect(track, 5, 5);
        QRectF fill = track;
        fill.setWidth(std::max(10.0, track.width() * shown_ / 100.0));
        QLinearGradient pg(fill.topLeft(), fill.topRight());
        pg.setColorAt(0, QColor("#ffd93d"));
        pg.setColorAt(1, QColor("#7cf5d4"));
        p.setBrush(pg);
        p.drawRoundedRect(fill, 5, 5);

        f.setPixelSize(14);
        p.setFont(f);
        p.setPen(QColor(255, 255, 255, 225));
        p.drawText(QRectF(track.left(), track.bottom() + 12, track.width() - 70, 24), Qt::AlignLeft | Qt::AlignVCenter, msg_);
        p.drawText(QRectF(track.right() - 70, track.bottom() + 12, 70, 24), Qt::AlignRight | Qt::AlignVCenter,
            QString("%1%").arg(int(shown_)));
    }

private:
    QTimer timer_;
    double shown_ = 0, target_ = 0, phase_ = 0;
    QString msg_ = "Starting…";
};

// ============================================================================
//  Main window
// ============================================================================
static QPushButton* mkBtn(const QString& text, const QString& role, const QString& tip = QString())
{
    auto* b = new QPushButton(text);
    b->setProperty("role", role);
    b->setCursor(Qt::PointingHandCursor);
    b->setMinimumHeight(40);
    b->setToolTip(tip);
    return b;
}

static QFrame* makeToolbar(const QList<QWidget*>& items, QWidget* trailing = nullptr)
{
    auto* f = new QFrame;
    f->setObjectName("toolbar");
    auto* h = new QHBoxLayout(f);
    h->setContentsMargins(12, 10, 12, 10);
    h->setSpacing(10);
    for (auto* w : items) h->addWidget(w);
    h->addStretch(1);
    if (trailing) h->addWidget(trailing);
    return f;
}

static QWidget* makePage(QFrame* toolbar, QWidget* content)
{
    auto* w = new QWidget;
    auto* v = new QVBoxLayout(w);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(12);
    v->addWidget(toolbar);
    v->addWidget(content, 1);
    return w;
}

static const struct { const char* hex; const char* tip; } kSwatches[8] = {
    { "#00ffff", "Cyan (default)" }, { "#ff5fa2", "Bubblegum" }, { "#ffd93d", "Sunshine" }, { "#7cff6b", "Lime" },
    { "#ff9f43", "Tangerine" },      { "#a66bff", "Grape" },     { "#ffffff", "Snow" },     { "#ff5252", "Cherry" } };

class MainWindow : public QMainWindow {
public:
    MainWindow()
    {
        setWindowTitle("EfficientNetB0 Keypoints Detection - Qt (ONNX)");
        resize(1500, 900);
        setMinimumSize(1100, 700);
        buildUi();
        redecodeTimer_.setSingleShot(true);
        redecodeTimer_.setInterval(40);
        connect(&redecodeTimer_, &QTimer::timeout, this, [this] { redecode(); });
        setSolidColor(QColor("#00ffff"), false);
        syncOverlays();
        updateButtons();
    }
    ~MainWindow() override { stopStream(vid_); stopStream(cam_); }

    void loadDefaultModel()
    {
        const QStringList dirs = { QCoreApplication::applicationDirPath(), QDir::currentPath(),
                                   QCoreApplication::applicationDirPath() + "/models" };
        const QStringList names = { "EfficientNetB0_keypoints_full.onnx" };
        for (const QString& d : dirs)
            for (const QString& n : names) {
                const QString p = d + "/" + n;
                if (QFileInfo::exists(p) && loadModel(p, true)) return;
            }
        setStatus("No model loaded — click “Load model (ONNX)” to begin.");
    }

private:
    struct Stream { CaptureWorker* w = nullptr; quint64 gen = 0; bool paused = false; };
    struct Cell { QString path; cv::Mat img; Landmarks pts; QImage result; };

    // ---------------------------------------------------------------- UI
    void buildUi()
    {
        auto* root = new QWidget;
        root->setObjectName("root");
        setCentralWidget(root);
        auto* v = new QVBoxLayout(root);
        v->setContentsMargins(16, 14, 16, 8);
        v->setSpacing(12);
        v->addWidget(buildHeader());

        auto* body = new QHBoxLayout;
        body->setSpacing(14);
        body->addWidget(buildSidebar());
        body->addWidget(buildTabs(), 1);
        v->addLayout(body, 1);

        stMode_ = new QLabel("Mode: Image");
        stModel_ = new QLabel("Model: —");
        stInfer_ = new QLabel("⏱ — ms");
        stFps_ = new QLabel("FPS —");
        for (auto* l : { stMode_, stModel_, stInfer_, stFps_ }) {
            l->setObjectName("statusChip");
            statusBar()->addPermanentWidget(l);
        }
        statusBar()->setSizeGripEnabled(false);
    }

    QWidget* buildHeader()
    {
        auto* f = new QFrame;
        f->setObjectName("header");
        auto* h = new QHBoxLayout(f);
        h->setContentsMargins(24, 14, 18, 14);

        auto* tv = new QVBoxLayout;
        tv->setSpacing(2);
        auto* title = new QLabel("📟 Makers - Face Landmark Detection");
        title->setObjectName("appTitle");
        auto* sub = new QLabel("EfficientNetB0 Keypoints Detection - Qt (ONNX)");
        sub->setObjectName("appSub");
        tv->addWidget(title);
        tv->addWidget(sub);
        h->addLayout(tv);
        h->addStretch(1);

        modelChip_ = new QLabel("🧠 No model loaded");
        modelChip_->setObjectName("chip");
        btnLoad_ = mkBtn("📂  Load model (ONNX)", "glass", "Load another keypoints .onnx model");
        h->addWidget(modelChip_);
        h->addSpacing(10);
        h->addWidget(btnLoad_);
        connect(btnLoad_, &QPushButton::clicked, this, [this] {
            const QString f = QFileDialog::getOpenFileName(this, "Load model (ONNX)", lastDir_,
                "ONNX models (*.onnx);;All files (*)");
            if (!f.isEmpty()) { lastDir_ = QFileInfo(f).absolutePath(); loadModel(f); }
            });
        return f;
    }

    QFrame* makeCard(const QString& title, QVBoxLayout*& lay)
    {
        auto* c = new QFrame;
        c->setObjectName("card");
        lay = new QVBoxLayout(c);
        lay->setContentsMargins(16, 14, 16, 16);
        lay->setSpacing(8);
        auto* t = new QLabel(title);
        t->setObjectName("cardTitle");
        lay->addWidget(t);
        return c;
    }

    QWidget* buildSidebar()
    {
        auto* side = new QWidget;
        side->setFixedWidth(330);
        auto* sv = new QVBoxLayout(side);
        sv->setContentsMargins(0, 0, 0, 0);
        sv->setSpacing(12);

        // --- model card
        QVBoxLayout* ml;
        sv->addWidget(makeCard("MODEL", ml));
        modelName_ = new QLabel("—");
        modelName_->setWordWrap(true);
        modelName_->setStyleSheet("font-size:15px; font-weight:700; color:white;");
        modelInfo_ = new QLabel("Load an ONNX model to start.");
        modelInfo_->setObjectName("muted");
        modelInfo_->setWordWrap(true);
        cudaChk_ = new QCheckBox("Use GPU (CUDA) - auto fallback to CPU");
        cudaChk_->setChecked(true);
        ml->addWidget(modelName_);
        ml->addWidget(modelInfo_);
        ml->addWidget(cudaChk_);
        connect(cudaChk_, &QCheckBox::toggled, this, [this] { if (!modelPath_.isEmpty()) loadModel(modelPath_); });

        // --- dot style card
        QVBoxLayout* dl;
        sv->addWidget(makeCard("DOT STYLE", dl));
        {
            auto* hb = new QHBoxLayout;
            hb->addWidget(new QLabel("Dot size  (dot_radius)"));
            hb->addStretch(1);
            radiusBadge_ = new QLabel("4");
            radiusBadge_->setObjectName("valueBadge");
            hb->addWidget(radiusBadge_);
            dl->addLayout(hb);
            radiusSlider_ = new QSlider(Qt::Horizontal);
            radiusSlider_->setRange(1, 20);
            radiusSlider_->setValue(4);
            radiusSlider_->setCursor(Qt::PointingHandCursor);
            dl->addWidget(radiusSlider_);
            connect(radiusSlider_, &QSlider::valueChanged, this, [this](int v) {
                opts_.radius = v;
                radiusBadge_->setText(QString::number(v));
                styleChanged();
                });
        }
        {
            auto* hb = new QHBoxLayout;
            hb->addWidget(new QLabel("One-color dots"));
            hb->addStretch(1);
            colorBadge_ = new QLabel("#00FFFF");
            colorBadge_->setObjectName("valueBadge");
            hb->addWidget(colorBadge_);
            dl->addLayout(hb);

            auto* grid = new QGridLayout;
            grid->setSpacing(8);
            for (int k = 0; k < 8; ++k) {
                auto* b = new QPushButton;
                b->setFixedSize(34, 34);
                b->setCursor(Qt::PointingHandCursor);
                b->setToolTip(kSwatches[k].tip);
                const QColor c(kSwatches[k].hex);
                swatchColors_[k] = c;
                swatchBtns_[k] = b;
                connect(b, &QPushButton::clicked, this, [this, c] { setSolidColor(c, true); });
                grid->addWidget(b, k / 4, k % 4);
            }
            dl->addLayout(grid);
            auto* custom = mkBtn("🎨  Custom color…", "info", "Pick any color for the one-color style");
            custom->setMinimumHeight(34);
            connect(custom, &QPushButton::clicked, this, [this] {
                const QColor c = QColorDialog::getColor(opts_.solid(), this, "Pick dot color");
                if (c.isValid()) setSolidColor(c, true);
                });
            dl->addWidget(custom);
        }

        // --- result card
        QVBoxLayout* rl;
        sv->addWidget(makeCard("LANDMARKS", rl), 1);
        resultCount_ = new QLabel("—");
        resultCount_->setObjectName("bigCount");
        resultNote_ = new QLabel("Run an image, video, webcam or folder to see points.");
        resultNote_->setObjectName("muted");
        resultNote_->setWordWrap(true);
        auto* tip = new QLabel("✨ Tip: use the floating color bar at the bottom of the result view to switch between "
            "one color, rainbow and confetti styles.");
        tip->setObjectName("muted");
        tip->setWordWrap(true);
        rl->addWidget(resultCount_);
        rl->addWidget(resultNote_);
        rl->addSpacing(6);
        rl->addWidget(tip);
        rl->addStretch(1);
        return side;
    }

    // Floating color-style bar (one per result view; all kept in sync).
    QWidget* buildColorBar()
    {
        auto* bar = new QFrame;
        bar->setObjectName("floatBar");
        auto* h = new QHBoxLayout(bar);
        h->setContentsMargins(14, 8, 14, 8);
        h->setSpacing(8);
        auto* lbl = new QLabel("🎨 Dots");
        lbl->setObjectName("floatLbl");
        h->addWidget(lbl);

        auto* grp = new QButtonGroup(bar);
        grp->setExclusive(true);
        const char* names[3] = { "One color", "🌈 Rainbow", "🎉 Confetti" };
        const char* tips[3] = { "Single color chosen in the left panel", "Rainbow gradient over the keypoints",
                                "Candy-colored confetti dots with glow" };
        std::array<QPushButton*, 3> bt{};
        for (int i = 0; i < 3; ++i) {
            auto* b = new QPushButton(names[i]);
            b->setProperty("role", "chip");
            b->setCheckable(true);
            b->setCursor(Qt::PointingHandCursor);
            b->setToolTip(tips[i]);
            b->setMinimumHeight(32);
            grp->addButton(b, i);
            h->addWidget(b);
            connect(b, &QPushButton::clicked, this, [this, i] { setColorMode(i); });
            bt[i] = b;
        }
        bt[opts_.mode.load()]->setChecked(true);
        overlayBtns_.push_back(bt);
        return bar;
    }

    QWidget* withOverlay(QWidget* content) { return new OverlayHost(content, buildColorBar()); }

    void addTabPage(QWidget* page, const QString& label) { tabBar_->addTab(label); stack_->addWidget(page); }

    QWidget* buildTabs()
    {
        auto* box = new QWidget;
        auto* boxLay = new QVBoxLayout(box);
        boxLay->setContentsMargins(0, 0, 0, 0);
        boxLay->setSpacing(14);

        tabBar_ = new QTabBar;
        tabBar_->setDrawBase(false);
        tabBar_->setExpanding(false);
        tabBar_->setUsesScrollButtons(false);
        tabBar_->setCursor(Qt::PointingHandCursor);
        stack_ = new QStackedWidget;

        auto* tabRow = new QHBoxLayout;
        tabRow->setContentsMargins(0, 0, 0, 0);
        tabRow->addWidget(tabBar_);
        tabRow->addStretch(1);
        boxLay->addLayout(tabRow);
        boxLay->addWidget(stack_, 1);

        // ---------------- Image
        imgView_ = new ImageView("🙂", "Select an image with a face\nJPG · PNG · BMP · WEBP · TIFF");
        btnImgSelect_ = mkBtn("🖼  Select Image", "primary");
        btnImgClear_ = mkBtn("🧹  Clear", "danger");
        btnImgSave_ = mkBtn("💾  Save Result", "success");
        addTabPage(makePage(makeToolbar({ btnImgSelect_, btnImgClear_, btnImgSave_ }), withOverlay(imgView_)), "🖼  Image");

        // ---------------- Video
        vidView_ = new ImageView("🎞", "Select a video file to run face landmarks\nMP4 · AVI · MOV · MKV · WEBM");
        btnVidSelect_ = mkBtn("🎞  Select Video", "primary");
        btnVidPlay_ = mkBtn("▶  Play", "success");
        btnVidStop_ = mkBtn("⏹  Stop", "danger");
        btnVidClear_ = mkBtn("🧹  Clear", "warn");
        addTabPage(makePage(makeToolbar({ btnVidSelect_, btnVidPlay_, btnVidStop_, btnVidClear_ }), withOverlay(vidView_)), "🎞  Video");

        // ---------------- Webcam
        camView_ = new ImageView("📹", "Press “Start Webcam” for live face landmarks");
        btnCamStart_ = mkBtn("📹  Start Webcam", "success");
        btnCamSwap_ = mkBtn("🔄  Swap Cam", "info", "Switch between built-in / USB cameras");
        btnCamStop_ = mkBtn("⏹  Stop", "danger");
        btnCamClear_ = mkBtn("🧹  Clear", "warn");
        btnCamCapture_ = mkBtn("📸  Capture", "primary", "Save the current annotated frame");
        btnCamRescan_ = mkBtn("🔍  Rescan", "neutral", "Look for available cameras");
        camLabel_ = new QLabel("📷 not scanned");
        camLabel_->setObjectName("muted");
        addTabPage(makePage(makeToolbar({ btnCamStart_, btnCamSwap_, btnCamStop_, btnCamClear_, btnCamCapture_, btnCamRescan_ },
            camLabel_), withOverlay(camView_)), "📹  Webcam");

        // ---------------- Folder
        auto* grid = new QWidget;
        auto* gl = new QGridLayout(grid);
        gl->setContentsMargins(0, 0, 0, 0);
        gl->setSpacing(12);
        for (int i = 0; i < 4; ++i) {
            folderViews_[i] = new ImageView("🙂", QString("Slot %1").arg(i + 1));
            gl->addWidget(folderViews_[i], i / 2, i % 2);
        }
        gl->setRowStretch(0, 1); gl->setRowStretch(1, 1);
        gl->setColumnStretch(0, 1); gl->setColumnStretch(1, 1);
        btnFolderSelect_ = mkBtn("📁  Select Folder", "primary");
        btnFolderShuffle_ = mkBtn("🔀  Shuffle 4 Images", "info");
        btnFolderClear_ = mkBtn("🧹  Clear", "danger");
        btnFolderSave_ = mkBtn("💾  Save Result", "success");
        folderLabel_ = new QLabel("no folder selected");
        folderLabel_->setObjectName("muted");
        addTabPage(makePage(makeToolbar({ btnFolderSelect_, btnFolderShuffle_, btnFolderClear_, btnFolderSave_ },
            folderLabel_), withOverlay(grid)), "📁  Folder");

        // ---------------- wiring
        connect(btnImgSelect_, &QPushButton::clicked, this, [this] { selectImage(); });
        connect(btnImgClear_, &QPushButton::clicked, this, [this] { clearImage(); });
        connect(btnImgSave_, &QPushButton::clicked, this, [this] { saveImage(); });

        connect(btnVidSelect_, &QPushButton::clicked, this, [this] { selectVideo(); });
        connect(btnVidPlay_, &QPushButton::clicked, this, [this] { togglePlay(); });
        connect(btnVidStop_, &QPushButton::clicked, this, [this] { stopStream(vid_); setStatus("Video stopped."); updateButtons(); });
        connect(btnVidClear_, &QPushButton::clicked, this, [this] { clearVideo(); });

        connect(btnCamStart_, &QPushButton::clicked, this, [this] { startCam(); });
        connect(btnCamSwap_, &QPushButton::clicked, this, [this] { swapCam(); });
        connect(btnCamStop_, &QPushButton::clicked, this, [this] { stopStream(cam_); setStatus("Webcam stopped."); updateButtons(); });
        connect(btnCamClear_, &QPushButton::clicked, this, [this] { clearCam(); });
        connect(btnCamCapture_, &QPushButton::clicked, this, [this] { captureCam(); });
        connect(btnCamRescan_, &QPushButton::clicked, this, [this] { scanCams(); updateButtons(); });

        connect(btnFolderSelect_, &QPushButton::clicked, this, [this] { selectFolder(); });
        connect(btnFolderShuffle_, &QPushButton::clicked, this, [this] { shuffle4(); });
        connect(btnFolderClear_, &QPushButton::clicked, this, [this] { clearFolder(); });
        connect(btnFolderSave_, &QPushButton::clicked, this, [this] { saveFolder(); });

        connect(tabBar_, &QTabBar::currentChanged, this, [this](int i) {
            stack_->setCurrentIndex(i);
            stopStream(vid_);
            stopStream(cam_);
            static const char* modes[] = { "Image", "Video", "Webcam", "Folder" };
            stMode_->setText(QString("Mode: %1").arg(modes[i]));
            stFps_->setText("FPS —");
            showCount(0, 0);
            if (i == 0 && !imgMat_.empty()) redisplayImage();
            if (i == 3) redisplayFolder();
            updateButtons();
            });
        return box;
    }

    // ---------------------------------------------------------------- color / style
    void syncOverlays()
    {
        const int m = opts_.mode.load();
        for (auto& bt : overlayBtns_) bt[m]->setChecked(true);
    }

    void setColorMode(int m)
    {
        opts_.mode = m;
        syncOverlays();
        styleChanged();
    }

    void setSolidColor(const QColor& c, bool switchToSolid)
    {
        opts_.rgb = unsigned((c.red() << 16) | (c.green() << 8) | c.blue());
        colorBadge_->setText(c.name().toUpper());
        styleSwatches();
        updateSolidIcons();
        if (switchToSolid) { opts_.mode = 0; syncOverlays(); }
        styleChanged();
    }

    void styleSwatches()
    {
        const QColor cur = opts_.solid();
        for (int k = 0; k < 8; ++k) {
            const bool sel = swatchColors_[k].rgb() == cur.rgb();
            swatchBtns_[k]->setStyleSheet(QString(
                "QPushButton{background:%1;border:%2px solid %3;border-radius:17px;}"
                "QPushButton:hover{border:3px solid white;}")
                .arg(kSwatches[k].hex).arg(sel ? 3 : 2).arg(sel ? "#ffffff" : "rgba(255,255,255,70)"));
        }
    }

    void updateSolidIcons()
    {
        QPixmap pm(16, 16);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        p.setRenderHint(QPainter::Antialiasing);
        p.setPen(QPen(Qt::white, 1.5));
        p.setBrush(opts_.solid());
        p.drawEllipse(QRectF(1.5, 1.5, 13, 13));
        p.end();
        for (auto& bt : overlayBtns_) bt[0]->setIcon(QIcon(pm));
    }

    void styleChanged()
    {
        opts_.ver++;
        redecodeTimer_.start();       // image / folder re-draw; streams pick the change up themselves
    }

    // ---------------------------------------------------------------- common
    void setStatus(const QString& m) { statusBar()->showMessage(m, 9000); }

    bool ensureModel()
    {
        if (det_.loaded()) return true;
        QMessageBox::information(this, "No model", "Please load an ONNX model first (📂 Load model (ONNX)).");
        return false;
    }

    bool loadModel(const QString& path, bool silent = false)
    {
        stopStream(vid_);
        stopStream(cam_);
        QApplication::setOverrideCursor(Qt::WaitCursor);
        setStatus("Loading model…");
        QCoreApplication::processEvents();
        QString err;
        const bool ok = det_.load(path, cudaChk_->isChecked(), err);
        QApplication::restoreOverrideCursor();
        if (!ok) {
            modelPath_.clear();
            updateModelInfo();
            setStatus("❌ Failed to load model.");
            if (!silent) QMessageBox::critical(this, "Model error", "Could not load the model:\n\n" + err);
            return false;
        }
        modelPath_ = path;
        updateModelInfo();
        reinferAll();
        updateButtons();
        setStatus(QString("✅ Model loaded: %1").arg(det_.modelName()));
        return true;
    }

    void updateModelInfo()
    {
        if (!det_.loaded()) {
            modelChip_->setText("🧠 No model loaded");
            modelName_->setText("—");
            modelInfo_->setText("Load an ONNX model to start.");
            stModel_->setText("Model: —");
            return;
        }
        modelChip_->setText("🧠 " + det_.modelName());
        modelName_->setText(det_.modelName());
        modelInfo_->setText(QString("Input %1×%2 (%3)  ·  %4")
            .arg(det_.inW()).arg(det_.inH()).arg(det_.isNchw() ? "NCHW" : "NHWC").arg(det_.provider()));
        stModel_->setText(QString("Model: %1 (%2)").arg(det_.modelName(), det_.provider()));
    }

    void showError(const QString& m)
    {
        setStatus("⚠ " + m);
        QMessageBox::warning(this, "Inference error", m);
    }

    void showCount(int pts, int faces)
    {
        if (pts <= 0) {
            resultCount_->setText("—");
            resultNote_->setText("Run an image, video, webcam or folder to see points.");
            return;
        }
        resultCount_->setText(QString::number(pts));
        resultNote_->setText(faces > 1 ? QString("landmark points across %1 images").arg(faces)
            : QString("landmark points on the face"));
    }

    void redecode()
    {
        const int i = tabBar_->currentIndex();
        if (i == 0 && !imgMat_.empty()) redisplayImage();
        else if (i == 3) redisplayFolder();
    }

    void reinferAll()
    {
        if (!imgMat_.empty()) runImageInference();
        bool any = false;
        for (auto& c : cells_) if (!c.img.empty()) {
            try { c.pts = det_.forward(c.img); any = true; }
            catch (const std::exception& e) { showError(e.what()); return; }
        }
        if (any) redisplayFolder();
    }

    void updateButtons()
    {
        btnImgClear_->setEnabled(!imgMat_.empty());
        btnImgSave_->setEnabled(!imgResult_.isNull());

        const bool vr = vid_.w != nullptr;
        btnVidPlay_->setEnabled(!vidPath_.isEmpty());
        btnVidPlay_->setText(!vr ? "▶  Play" : (vid_.paused ? "▶  Resume" : "⏸  Pause"));
        btnVidStop_->setEnabled(vr);
        btnVidClear_->setEnabled(!vidPath_.isEmpty() || vidView_->hasImage());

        const bool cr = cam_.w != nullptr;
        btnCamStart_->setEnabled(!cr);
        btnCamStop_->setEnabled(cr);
        btnCamClear_->setEnabled(cr || camView_->hasImage());
        btnCamCapture_->setEnabled(!camLast_.isNull());
        if (cams_.empty()) camLabel_->setText(camScanned_ ? "📷 no camera found" : "📷 not scanned yet");
        else camLabel_->setText(QString("📷 Camera #%1  (%2 of %3)").arg(cams_[camPos_]).arg(camPos_ + 1).arg(cams_.size()));

        bool anyCell = false, anyResult = false;
        for (auto& c : cells_) { anyCell |= !c.img.empty(); anyResult |= !c.result.isNull(); }
        btnFolderShuffle_->setEnabled(!folderImages_.isEmpty());
        btnFolderClear_->setEnabled(anyCell);
        btnFolderSave_->setEnabled(anyResult);
    }

    // ---------------------------------------------------------------- image mode
    void selectImage()
    {
        if (!ensureModel()) return;
        const QString f = QFileDialog::getOpenFileName(this, "Select image", lastDir_,
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff *.jfif);;All files (*)");
        if (f.isEmpty()) return;
        lastDir_ = QFileInfo(f).absolutePath();
        cv::Mat m = loadMat(f);
        if (m.empty()) { showError("Could not read this image."); return; }
        imgMat_ = m;
        imgPath_ = f;
        runImageInference();
        updateButtons();
    }

    void runImageInference()
    {
        QElapsedTimer t;  t.start();
        try { imgPts_ = det_.forward(imgMat_); }
        catch (const std::exception& e) { showError(e.what()); return; }
        stInfer_->setText(QString("⏱ %1 ms").arg(t.nsecsElapsed() / 1e6, 0, 'f', 1));
        redisplayImage();
    }

    void redisplayImage()
    {
        if (imgMat_.empty() || imgPts_.empty()) return;
        imgResult_ = annotate(imgMat_, imgPts_, opts_);
        imgView_->setImage(imgResult_);
        showCount(int(imgPts_.size()), 1);
        setStatus(QString("🖼 %1 — %2 landmarks (%3×%4)")
            .arg(QFileInfo(imgPath_).fileName()).arg(imgPts_.size()).arg(imgMat_.cols).arg(imgMat_.rows));
        updateButtons();
    }

    void clearImage()
    {
        imgMat_.release(); imgPts_.clear(); imgResult_ = QImage(); imgPath_.clear();
        imgView_->clearImage();
        showCount(0, 0);
        setStatus("Image cleared.");
        updateButtons();
    }

    void saveImage()
    {
        if (imgResult_.isNull()) return;
        const QString def = lastDir_ + "/" + QFileInfo(imgPath_).completeBaseName() + "_landmarks.png";
        const QString f = QFileDialog::getSaveFileName(this, "Save result", def, "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)");
        if (f.isEmpty()) return;
        setStatus(imgResult_.save(f, nullptr, 95) ? "💾 Saved: " + f : "⚠ Could not save the file.");
    }

    // ---------------------------------------------------------------- streams (video / webcam)
    void startStream(Stream& st, CaptureWorker::Source src, const QString& path, int camIdx,
        ImageView* view, QImage* last)
    {
        stopStream(st);
        const quint64 gen = ++st.gen;
        auto* w = new CaptureWorker(
            &det_, src, path, camIdx, &opts_, this,
            [this, gen, &st, view, last](const QImage& img, double fps, double ms, int n) {
                if (gen != st.gen || !st.w) return;          // stale frame from a stopped worker
                view->setImage(img);
                if (last) *last = img;
                st.w->ack();
                stInfer_->setText(QString("⏱ %1 ms").arg(ms, 0, 'f', 1));
                stFps_->setText(QString("FPS %1").arg(fps, 0, 'f', 1));
                showCount(n, 1);
                if (last && !btnCamCapture_->isEnabled()) btnCamCapture_->setEnabled(true);
                if (!btnVidClear_->isEnabled() || !btnCamClear_->isEnabled()) updateButtons();
            },
            [this, gen, &st](const QString& msg) {
                if (gen != st.gen) return;
                setStatus("⚠ " + msg);
                QMessageBox::warning(this, "Stream error", msg);
            });
        st.w = w;
        st.paused = false;

        connect(w, &QThread::finished, this, [this, w, gen, &st] {
            if (gen != st.gen) return;
            ++st.gen;
            st.w = nullptr;
            st.paused = false;
            w->wait();
            w->deleteLater();
            stFps_->setText("FPS —");
            setStatus("Stream finished.");
            updateButtons();
            });
        w->start();
        updateButtons();
    }

    void stopStream(Stream& st)
    {
        if (!st.w) return;
        ++st.gen;                       // invalidates any queued callbacks from this worker
        st.w->requestStop();
        st.w->wait();
        delete st.w;
        st.w = nullptr;
        st.paused = false;
        if (stFps_) stFps_->setText("FPS —");
    }

    // ---------------------------------------------------------------- video mode
    void selectVideo()
    {
        if (!ensureModel()) return;
        const QString f = QFileDialog::getOpenFileName(this, "Select video", lastDir_,
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv *.webm *.m4v *.flv);;All files (*)");
        if (f.isEmpty()) return;
        lastDir_ = QFileInfo(f).absolutePath();
        vidPath_ = f;
        startStream(vid_, CaptureWorker::Video, vidPath_, 0, vidView_, nullptr);
        setStatus("🎞 Playing: " + QFileInfo(f).fileName());
    }

    void togglePlay()
    {
        if (vidPath_.isEmpty() || !ensureModel()) return;
        if (!vid_.w) {
            startStream(vid_, CaptureWorker::Video, vidPath_, 0, vidView_, nullptr);
            setStatus("🎞 Playing: " + QFileInfo(vidPath_).fileName());
        }
        else {
            vid_.paused = !vid_.paused;
            vid_.w->setPaused(vid_.paused);
            setStatus(vid_.paused ? "⏸ Paused" : "▶ Resumed");
            updateButtons();
        }
    }

    void clearVideo()
    {
        stopStream(vid_);
        vidPath_.clear();
        vidView_->clearImage();
        showCount(0, 0);
        setStatus("Video cleared.");
        updateButtons();
    }

    // ---------------------------------------------------------------- webcam mode
    void scanCams()
    {
        stopStream(cam_);
        const int old = cams_.empty() ? -1 : cams_[camPos_];
        QApplication::setOverrideCursor(Qt::WaitCursor);
        setStatus("🔍 Scanning for cameras…");
        QCoreApplication::processEvents();
        cams_.clear();
        for (int i = 0; i < 6; ++i) {
            cv::VideoCapture c;
            if (openCamera(c, i)) cams_.push_back(i);
            c.release();
        }
        QApplication::restoreOverrideCursor();
        camScanned_ = true;
        camPos_ = 0;
        for (size_t k = 0; k < cams_.size(); ++k) if (cams_[k] == old) camPos_ = int(k);
        setStatus(cams_.empty() ? "⚠ No camera found." : QString("📷 %1 camera(s) found.").arg(cams_.size()));
    }

    void startCam()
    {
        if (!ensureModel()) return;
        if (cams_.empty()) scanCams();
        if (cams_.empty()) {
            updateButtons();
            QMessageBox::information(this, "Webcam", "No camera was found. Plug one in and press “Rescan”.");
            return;
        }
        startStream(cam_, CaptureWorker::Camera, QString(), cams_[camPos_], camView_, &camLast_);
        setStatus(QString("📹 Live on camera #%1").arg(cams_[camPos_]));
    }

    void swapCam()
    {
        if (cams_.empty()) scanCams();
        if (cams_.size() < 2) {
            setStatus(cams_.empty() ? "⚠ No camera found." : "Only one camera available.");
            updateButtons();
            return;
        }
        const bool wasRunning = cam_.w != nullptr;
        stopStream(cam_);
        camPos_ = (camPos_ + 1) % int(cams_.size());
        if (wasRunning) startCam();
        else setStatus(QString("📷 Selected camera #%1").arg(cams_[camPos_]));
        updateButtons();
    }

    void clearCam()
    {
        stopStream(cam_);
        camView_->clearImage();
        camLast_ = QImage();
        showCount(0, 0);
        setStatus("Webcam view cleared.");
        updateButtons();
    }

    void captureCam()
    {
        if (camLast_.isNull()) return;
        const QString dir = QStandardPaths::writableLocation(QStandardPaths::PicturesLocation) + "/MakersFaceLandmark";
        QDir().mkpath(dir);
        const QString f = dir + "/capture_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") + ".png";
        setStatus(camLast_.save(f) ? "📸 Captured: " + f : "⚠ Could not save the capture.");
    }

    // ---------------------------------------------------------------- folder mode
    void selectFolder()
    {
        if (!ensureModel()) return;
        const QString d = QFileDialog::getExistingDirectory(this, "Select image folder", lastDir_);
        if (d.isEmpty()) return;
        lastDir_ = d;
        const QStringList imgs = collectImages(d);
        if (imgs.isEmpty()) {
            QMessageBox::information(this, "Folder", "No images were found in this folder.");
            return;
        }
        folderImages_ = imgs;
        folderLabel_->setText(QString("📁 %1  ·  %2 images").arg(QFileInfo(d).fileName()).arg(imgs.size()));
        shuffle4();
    }

    int redisplayCell(int i)
    {
        Cell& c = cells_[i];
        if (c.img.empty() || c.pts.empty()) return 0;
        c.result = annotate(c.img, c.pts, opts_);
        folderViews_[i]->setImage(c.result);
        folderViews_[i]->setCaption(QFileInfo(c.path).fileName());
        return int(c.pts.size());
    }

    void redisplayFolder()
    {
        int total = 0, imgs = 0;
        for (int i = 0; i < 4; ++i) { const int n = redisplayCell(i); total += n; imgs += n > 0 ? 1 : 0; }
        showCount(total, imgs);
        updateButtons();
    }

    void shuffle4()
    {
        if (!ensureModel() || folderImages_.isEmpty()) return;
        QStringList l = folderImages_;
        std::shuffle(l.begin(), l.end(), *QRandomGenerator::global());
        const int n = std::min<int>(4, l.size());

        QApplication::setOverrideCursor(Qt::WaitCursor);
        for (int i = 0; i < 4; ++i) { cells_[i] = Cell(); folderViews_[i]->clearImage(); }
        QElapsedTimer t;  t.start();
        int done = 0, total = 0;
        for (int i = 0; i < n; ++i) {
            Cell& c = cells_[i];
            c.path = l[i];
            c.img = loadMat(l[i]);
            if (c.img.empty()) continue;
            try { c.pts = det_.forward(c.img); }
            catch (const std::exception& e) { QApplication::restoreOverrideCursor(); showError(e.what()); return; }
            total += redisplayCell(i);
            ++done;
            QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
        }
        QApplication::restoreOverrideCursor();
        showCount(total, done);
        stInfer_->setText(QString("⏱ %1 ms / img").arg(done ? t.elapsed() / done : 0));
        setStatus(QString("📁 Ran %1 random image(s) — %2 landmarks in total").arg(done).arg(total));
        updateButtons();
    }

    void clearFolder()
    {
        for (int i = 0; i < 4; ++i) { cells_[i] = Cell(); folderViews_[i]->clearImage(); }
        showCount(0, 0);
        setStatus("Folder results cleared.");
        updateButtons();
    }

    QImage composeGrid() const
    {
        const int cw = 1280, ch = 960, gap = 16;
        QImage out(2 * cw + 3 * gap, 2 * ch + 3 * gap, QImage::Format_RGB32);
        out.fill(QColor("#150f2e"));
        QPainter p(&out);
        p.setRenderHint(QPainter::SmoothPixmapTransform);
        for (int i = 0; i < 4; ++i) {
            if (cells_[i].result.isNull()) continue;
            const QImage s = cells_[i].result.scaled(cw, ch, Qt::KeepAspectRatio, Qt::SmoothTransformation);
            p.drawImage(gap + (i % 2) * (cw + gap) + (cw - s.width()) / 2,
                gap + (i / 2) * (ch + gap) + (ch - s.height()) / 2, s);
        }
        p.end();
        return out;
    }

    void saveFolder()
    {
        const QString f = QFileDialog::getSaveFileName(this, "Save grid result", lastDir_ + "/folder_grid_landmarks.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg)");
        if (f.isEmpty()) return;
        setStatus(composeGrid().save(f, nullptr, 95) ? "💾 Saved: " + f : "⚠ Could not save the file.");
    }

    // ---------------------------------------------------------------- members
    Detector det_;
    DrawOpts opts_;
    QString modelPath_, lastDir_ = QDir::homePath();
    QTimer redecodeTimer_;

    QTabBar* tabBar_ = nullptr;
    QStackedWidget* stack_ = nullptr;
    QLabel* modelChip_ = nullptr, * modelName_ = nullptr, * modelInfo_ = nullptr;
    QLabel* radiusBadge_ = nullptr, * colorBadge_ = nullptr, * resultCount_ = nullptr, * resultNote_ = nullptr;
    QLabel* stMode_ = nullptr, * stModel_ = nullptr, * stInfer_ = nullptr, * stFps_ = nullptr;
    QPushButton* btnLoad_ = nullptr;
    QCheckBox* cudaChk_ = nullptr;
    QSlider* radiusSlider_ = nullptr;
    std::array<QPushButton*, 8> swatchBtns_{};
    std::array<QColor, 8> swatchColors_{};
    std::vector<std::array<QPushButton*, 3>> overlayBtns_;      // one floating color bar per result view

    // image
    ImageView* imgView_ = nullptr;
    QPushButton* btnImgSelect_ = nullptr, * btnImgClear_ = nullptr, * btnImgSave_ = nullptr;
    cv::Mat imgMat_;
    Landmarks imgPts_;
    QImage imgResult_;
    QString imgPath_;

    // video
    ImageView* vidView_ = nullptr;
    QPushButton* btnVidSelect_ = nullptr, * btnVidPlay_ = nullptr, * btnVidStop_ = nullptr, * btnVidClear_ = nullptr;
    Stream vid_;
    QString vidPath_;

    // webcam
    ImageView* camView_ = nullptr;
    QPushButton* btnCamStart_ = nullptr, * btnCamSwap_ = nullptr, * btnCamStop_ = nullptr,
        * btnCamClear_ = nullptr, * btnCamCapture_ = nullptr, * btnCamRescan_ = nullptr;
    QLabel* camLabel_ = nullptr;
    Stream cam_;
    std::vector<int> cams_;
    int camPos_ = 0;
    bool camScanned_ = false;
    QImage camLast_;

    // folder
    std::array<ImageView*, 4> folderViews_{};
    QPushButton* btnFolderSelect_ = nullptr, * btnFolderShuffle_ = nullptr, * btnFolderClear_ = nullptr, * btnFolderSave_ = nullptr;
    QLabel* folderLabel_ = nullptr;
    QStringList folderImages_;
    std::array<Cell, 4> cells_;
};

// ============================================================================
//  main
// ============================================================================
int main(int argc, char** argv)
{
#if defined(_WIN32) && defined(NDEBUG)
    ::FreeConsole();             // Release: close the console window (Debug keeps it for logs)
#endif
    QApplication app(argc, argv);
    app.setApplicationName("EfficientNetB0 Keypoints Detection - Qt (ONNX)");
    app.setOrganizationName("Makers");
    app.setStyle("Fusion");
    app.setFont(QFont("Segoe UI", 10));

    Splash splash;
    splash.show();
    splash.step(8, "Starting up…");
    app.setStyleSheet(kStyle);
    splash.step(28, "Applying the cute theme…");

    MainWindow w;
    splash.step(55, "Building interface…");
    splash.step(70, "Initializing ONNX Runtime…");
    w.loadDefaultModel();
    splash.step(92, "Warming up the model…");
    splash.step(100, "Ready!");
    QThread::msleep(250);

    w.showMaximized();
    splash.close();
    return app.exec();
}