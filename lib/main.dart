// Aerial Threat Detection
// Offline object detection on drone / aerial images.
// Model: YOLOv8n trained on VisDrone (10 classes), exported to LiteRT (.tflite).
// Everything runs on the phone; no internet needed.

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

const List<String> kLabels = [
  'pedestrian', 'people', 'bicycle', 'car', 'van',
  'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor',
];

const List<Color> kColors = [
  Color(0xFF2196F3), Color(0xFF3F51B5), Color(0xFFFF9800), Color(0xFF00E5FF),
  Color(0xFF00C853), Color(0xFFFFEB3B), Color(0xFFFF4081), Color(0xFFE040FB),
  Color(0xFFFF5722), Color(0xFFD500F9),
];

void main() => runApp(const AerialApp());

class AerialApp extends StatelessWidget {
  const AerialApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Aerial Threat Detection',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
            seedColor: Colors.teal, brightness: Brightness.dark),
        useMaterial3: true,
      ),
      home: const DetectPage(),
    );
  }
}

class Detection {
  final Rect box; // in original image pixels
  final int cls;
  final double score;
  const Detection(this.box, this.cls, this.score);
}

// ---------------------------------------------------------------------------
// Pre-processing (runs in a background isolate so the UI stays smooth)
// ---------------------------------------------------------------------------
Map<String, dynamic> preprocess(Map<String, dynamic> args) {
  final bytes = File(args['path'] as String).readAsBytesSync();
  var image = img.decodeImage(bytes)!;
  image = img.bakeOrientation(image);

  final int s = args['size'] as int;
  final bool nchw = args['nchw'] as bool;

  // Letterbox: keep aspect ratio, pad with grey (114) like YOLO training.
  final double scale = math.min(s / image.width, s / image.height);
  final int nw = (image.width * scale).round();
  final int nh = (image.height * scale).round();
  final resized = img.copyResize(image,
      width: nw, height: nh, interpolation: img.Interpolation.linear);
  final int padX = (s - nw) ~/ 2;
  final int padY = (s - nh) ~/ 2;

  final int plane = s * s;
  final buf = Float32List(3 * plane)..fillRange(0, 3 * plane, 114 / 255.0);
  for (int y = 0; y < nh; y++) {
    for (int x = 0; x < nw; x++) {
      final p = resized.getPixel(x, y);
      final double r = p.r / 255.0;
      final double g = p.g / 255.0;
      final double b = p.b / 255.0;
      final int idx = (y + padY) * s + (x + padX);
      if (nchw) {
        buf[idx] = r;
        buf[plane + idx] = g;
        buf[2 * plane + idx] = b;
      } else {
        buf[idx * 3] = r;
        buf[idx * 3 + 1] = g;
        buf[idx * 3 + 2] = b;
      }
    }
  }

  return {
    'input': buf.buffer.asUint8List(),
    'scale': scale,
    'padX': padX,
    'padY': padY,
    'w': image.width,
    'h': image.height,
    'jpg': Uint8List.fromList(img.encodeJpg(image, quality: 90)),
  };
}

// ---------------------------------------------------------------------------
// Detector: loads the model and turns raw YOLO output into boxes
// ---------------------------------------------------------------------------
class Detector {
  late final Interpreter interpreter;
  late final List<int> inShape;
  late final List<int> outShape;

  bool get nchw => inShape[1] == 3; // [1,3,640,640] vs [1,640,640,3]
  int get size => nchw ? inShape[2] : inShape[1];

  static Future<Detector> load() async {
    final d = Detector();
    final options = InterpreterOptions()..threads = 4;
    d.interpreter =
        await Interpreter.fromAsset('assets/best.tflite', options: options);
    d.inShape = d.interpreter.getInputTensor(0).shape;
    d.outShape = d.interpreter.getOutputTensor(0).shape;
    return d;
  }

  /// Runs the model. Returns the raw output [1, A, B] and the time in ms.
  (List, int) run(Uint8List input) {
    final out = List.generate(
      outShape[0],
      (_) => List.generate(
          outShape[1], (_) => List<double>.filled(outShape[2], 0.0)),
    );
    final sw = Stopwatch()..start();
    interpreter.run(input, out);
    sw.stop();
    return (out, sw.elapsedMilliseconds);
  }

  /// Decodes YOLOv8 output: 4 box values (cx, cy, w, h) + 1 score per class,
  /// for each of 8400 candidate boxes. Then removes overlaps with NMS.
  List<Detection> decode(List raw, Map<String, dynamic> meta,
      {double conf = 0.25, double iouThr = 0.45}) {
    final List o = raw[0] as List;
    final bool channelsFirst = outShape[1] < outShape[2]; // [1,14,8400]
    final int n = channelsFirst ? outShape[2] : outShape[1];
    final int nc = (channelsFirst ? outShape[1] : outShape[2]) - 4;

    double v(int c, int i) =>
        channelsFirst ? (o[c] as List)[i] as double : (o[i] as List)[c] as double;

    // Some exports give boxes in 0..1, others in pixels. Detect which.
    double maxCoord = 0;
    for (int i = 0; i < n; i += 50) {
      maxCoord = math.max(maxCoord, v(0, i));
    }
    final double mul = maxCoord <= 2.0 ? size.toDouble() : 1.0;

    final double scale = meta['scale'] as double;
    final int padX = meta['padX'] as int;
    final int padY = meta['padY'] as int;
    final double w = (meta['w'] as int).toDouble();
    final double h = (meta['h'] as int).toDouble();

    final cands = <Detection>[];
    for (int i = 0; i < n; i++) {
      int best = 0;
      double bestScore = 0;
      for (int c = 0; c < nc; c++) {
        final s = v(4 + c, i);
        if (s > bestScore) {
          bestScore = s;
          best = c;
        }
      }
      if (bestScore < conf) continue;
      final cx = v(0, i) * mul, cy = v(1, i) * mul;
      final bw = v(2, i) * mul, bh = v(3, i) * mul;
      final x1 = ((cx - bw / 2) - padX) / scale;
      final y1 = ((cy - bh / 2) - padY) / scale;
      final x2 = ((cx + bw / 2) - padX) / scale;
      final y2 = ((cy + bh / 2) - padY) / scale;
      cands.add(Detection(
        Rect.fromLTRB(
          x1.clamp(0.0, w).toDouble(),
          y1.clamp(0.0, h).toDouble(),
          x2.clamp(0.0, w).toDouble(),
          y2.clamp(0.0, h).toDouble(),
        ),
        best,
        bestScore,
      ));
    }
    return _nms(cands, iouThr);
  }

  static List<Detection> _nms(List<Detection> d, double thr) {
    d.sort((a, b) => b.score.compareTo(a.score));
    final keep = <Detection>[];
    for (final det in d) {
      if (keep.length >= 300) break;
      var ok = true;
      for (final k in keep) {
        if (k.cls == det.cls && _iou(k.box, det.box) > thr) {
          ok = false;
          break;
        }
      }
      if (ok) keep.add(det);
    }
    return keep;
  }

  static double _iou(Rect a, Rect b) {
    final inter = a.intersect(b);
    if (inter.width <= 0 || inter.height <= 0) return 0;
    final i = inter.width * inter.height;
    return i / (a.width * a.height + b.width * b.height - i);
  }
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------
class DetectPage extends StatefulWidget {
  const DetectPage({super.key});

  @override
  State<DetectPage> createState() => _DetectPageState();
}

class _DetectPageState extends State<DetectPage> {
  Detector? _detector;
  String? _error;
  bool _busy = false;

  Uint8List? _jpg;
  Map<String, dynamic>? _meta;
  List? _raw;
  List<Detection> _dets = [];
  int _inferMs = 0;
  int _totalMs = 0;
  double _conf = 0.25;

  @override
  void initState() {
    super.initState();
    Detector.load().then((d) {
      setState(() => _detector = d);
    }).catchError((e) {
      setState(() => _error = 'Could not load model: $e');
    });
  }

  Future<void> _pick(ImageSource source) async {
    final det = _detector;
    if (det == null || _busy) return;
    final file = await ImagePicker().pickImage(source: source, maxWidth: 1600);
    if (file == null) return;

    setState(() => _busy = true);
    try {
      final total = Stopwatch()..start();
      final meta = await compute(preprocess, {
        'path': file.path,
        'size': det.size,
        'nchw': det.nchw,
      });
      final (raw, ms) = det.run(meta['input'] as Uint8List);
      final dets = det.decode(raw, meta, conf: _conf);
      total.stop();
      setState(() {
        _jpg = meta['jpg'] as Uint8List;
        _meta = meta;
        _raw = raw;
        _dets = dets;
        _inferMs = ms;
        _totalMs = total.elapsedMilliseconds;
      });
    } catch (e) {
      setState(() => _error = 'Detection failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  void _onConfChanged(double v) {
    setState(() {
      _conf = v;
      if (_raw != null && _meta != null && _detector != null) {
        _dets = _detector!.decode(_raw!, _meta!, conf: v);
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final counts = <int, int>{};
    for (final d in _dets) {
      counts[d.cls] = (counts[d.cls] ?? 0) + 1;
    }
    final sorted = counts.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));

    return Scaffold(
      appBar: AppBar(
        title: const Text('Aerial Threat Detection'),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: Center(
              child: Text(
                _detector == null ? 'Loading model…' : 'Offline • YOLOv8n',
                style: const TextStyle(fontSize: 12),
              ),
            ),
          ),
        ],
      ),
      body: Column(
        children: [
          if (_error != null)
            Container(
              width: double.infinity,
              color: Colors.red.shade900,
              padding: const EdgeInsets.all(8),
              child: Text(_error!, style: const TextStyle(fontSize: 12)),
            ),
          Expanded(
            child: Center(
              child: _busy
                  ? const CircularProgressIndicator()
                  : _jpg == null
                      ? const Padding(
                          padding: EdgeInsets.all(24),
                          child: Text(
                            'Pick a drone / aerial photo to detect people and vehicles.\n\nRuns fully offline on your phone.',
                            textAlign: TextAlign.center,
                          ),
                        )
                      : InteractiveViewer(
                          maxScale: 5,
                          child: AspectRatio(
                            aspectRatio: (_meta!['w'] as int) /
                                (_meta!['h'] as int),
                            child: Stack(
                              fit: StackFit.expand,
                              children: [
                                Image.memory(_jpg!, fit: BoxFit.fill),
                                CustomPaint(
                                  painter: BoxPainter(
                                    _dets,
                                    (_meta!['w'] as int).toDouble(),
                                    (_meta!['h'] as int).toDouble(),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
            ),
          ),
          if (_jpg != null) ...[
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text('${_dets.length} objects',
                      style: const TextStyle(fontWeight: FontWeight.bold)),
                  Text('Model: $_inferMs ms • Total: $_totalMs ms'),
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 8),
              child: Wrap(
                spacing: 6,
                runSpacing: 0,
                children: [
                  for (final e in sorted)
                    Chip(
                      visualDensity: VisualDensity.compact,
                      avatar: CircleAvatar(backgroundColor: kColors[e.key]),
                      label: Text('${kLabels[e.key]}: ${e.value}'),
                    ),
                ],
              ),
            ),
            Row(
              children: [
                const SizedBox(width: 12),
                Text('Confidence ${_conf.toStringAsFixed(2)}'),
                Expanded(
                  child: Slider(
                    value: _conf,
                    min: 0.10,
                    max: 0.90,
                    divisions: 16,
                    onChanged: _onConfChanged,
                  ),
                ),
              ],
            ),
          ],
          SafeArea(
            top: false,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 4, 12, 12),
              child: Row(
                children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: _detector == null || _busy
                          ? null
                          : () => _pick(ImageSource.gallery),
                      icon: const Icon(Icons.photo_library),
                      label: const Text('Gallery'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: FilledButton.tonalIcon(
                      onPressed: _detector == null || _busy
                          ? null
                          : () => _pick(ImageSource.camera),
                      icon: const Icon(Icons.photo_camera),
                      label: const Text('Camera'),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class BoxPainter extends CustomPainter {
  final List<Detection> dets;
  final double imgW, imgH;
  BoxPainter(this.dets, this.imgW, this.imgH);

  @override
  void paint(Canvas canvas, Size size) {
    final sx = size.width / imgW;
    final sy = size.height / imgH;
    for (final d in dets) {
      final color = kColors[d.cls];
      final r = Rect.fromLTRB(
          d.box.left * sx, d.box.top * sy, d.box.right * sx, d.box.bottom * sy);
      canvas.drawRect(
        r,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.5,
      );
      final tp = TextPainter(
        text: TextSpan(
          text: '${kLabels[d.cls]} ${(d.score * 100).round()}%',
          style: const TextStyle(
              color: Colors.black, fontSize: 9, fontWeight: FontWeight.bold),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final top = math.max(0.0, r.top - tp.height);
      canvas.drawRect(Rect.fromLTWH(r.left, top, tp.width + 4, tp.height),
          Paint()..color = color);
      tp.paint(canvas, Offset(r.left + 2, top));
    }
  }

  @override
  bool shouldRepaint(covariant BoxPainter old) => old.dets != dets;
}
