import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * Offline analysis for LSFGMine debug frame dumps.
 *
 * Run with Java 21 source-file mode:
 *   java tools/frame-dump/AnalyzeFrameDump.java run/debug/lsfgmine-frames/<capture>
 */
public final class AnalyzeFrameDump {
    private static final double LR = 0.2126;
    private static final double LG = 0.7152;
    private static final double LB = 0.0722;

    private record Frame(int ordinal, String kind, int sequence, double timestep,
                         double periodMs, Path file, BufferedImage image) {
    }

    private record Metrics(int ordinal, int sequence, double periodMs,
                           double prevMae, double nextMae, double clump,
                           double midMaeR, double midMaeG, double midMaeB,
                           double lumaBias, double edgeMinusCenterBias,
                           Path heatmap) {
    }

    private AnalyzeFrameDump() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            System.err.println("usage: java tools/frame-dump/AnalyzeFrameDump.java <capture-directory>");
            System.exit(2);
        }
        Path directory = Path.of(args[0]);
        List<Frame> frames = readFrames(directory);
        List<Metrics> metrics = analyze(frames, directory.resolve("analysis"));
        if (metrics.isEmpty()) {
            throw new IllegalArgumentException(
                    "No real-generated-real triples in " + directory + "; capture at least six normal 2x presents");
        }
        writeCsv(metrics, directory.resolve("analysis.csv"));
        printSummary(metrics, directory);
    }

    private static List<Frame> readFrames(Path directory) throws IOException {
        List<Frame> frames = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(directory.resolve("frames.csv"))) {
            String header = reader.readLine();
            if (!"ordinal,kind,sequence,timestep,period_ms,file".equals(header)) {
                throw new IllegalArgumentException("Unexpected frames.csv header: " + header);
            }
            for (String line; (line = reader.readLine()) != null; ) {
                if (line.isBlank()) {
                    continue;
                }
                String[] columns = line.split(",", -1);
                if (columns.length != 6) {
                    throw new IllegalArgumentException("Malformed frames.csv row: " + line);
                }
                Path file = directory.resolve(columns[5]);
                BufferedImage image = ImageIO.read(file.toFile());
                if (image == null) {
                    throw new IOException("ImageIO could not read " + file);
                }
                frames.add(new Frame(
                        Integer.parseInt(columns[0]), columns[1], Integer.parseInt(columns[2]),
                        Double.parseDouble(columns[3]), Double.parseDouble(columns[4]), file, image));
            }
        }
        frames.sort(Comparator.comparingInt(Frame::ordinal));
        return frames;
    }

    private static List<Metrics> analyze(List<Frame> frames, Path analysisDirectory) throws IOException {
        Files.createDirectories(analysisDirectory);
        List<Metrics> result = new ArrayList<>();
        for (int i = 1; i + 1 < frames.size(); i++) {
            Frame previous = frames.get(i - 1);
            Frame generated = frames.get(i);
            Frame next = frames.get(i + 1);
            if (!"real".equals(previous.kind()) || !"generated".equals(generated.kind())
                    || !"real".equals(next.kind())) {
                continue;
            }
            if (generated.sequence() != next.sequence()
                    || previous.sequence() + 1 != generated.sequence()) {
                continue;
            }
            requireSameSize(previous, generated, next);
            Path heatmap = analysisDirectory.resolve(String.format(
                    Locale.ROOT, "%06d-s%06d-midpoint-error.png",
                    generated.ordinal(), generated.sequence()));
            result.add(measure(previous, generated, next, heatmap));
        }
        return result;
    }

    private static void requireSameSize(Frame a, Frame b, Frame c) {
        int width = a.image().getWidth();
        int height = a.image().getHeight();
        if (b.image().getWidth() != width || c.image().getWidth() != width
                || b.image().getHeight() != height || c.image().getHeight() != height) {
            throw new IllegalArgumentException("Frame dimensions change inside a triple");
        }
    }

    private static Metrics measure(Frame previous, Frame generated, Frame next, Path heatmap)
            throws IOException {
        int width = generated.image().getWidth();
        int height = generated.image().getHeight();
        BufferedImage error = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        double prevAbs = 0.0;
        double nextAbs = 0.0;
        double[] midpointAbs = new double[3];
        double lumaBias = 0.0;
        double edgeBias = 0.0;
        double centerBias = 0.0;
        long edgePixels = 0;
        long centerPixels = 0;

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int p = previous.image().getRGB(x, y);
                int g = generated.image().getRGB(x, y);
                int n = next.image().getRGB(x, y);
                int[] pc = rgb(p);
                int[] gc = rgb(g);
                int[] nc = rgb(n);
                int[] heat = new int[3];
                double[] signed = new double[3];
                for (int channel = 0; channel < 3; channel++) {
                    prevAbs += Math.abs(gc[channel] - pc[channel]);
                    nextAbs += Math.abs(gc[channel] - nc[channel]);
                    double midpoint = (pc[channel] + nc[channel]) * 0.5;
                    signed[channel] = gc[channel] - midpoint;
                    midpointAbs[channel] += Math.abs(signed[channel]);
                    heat[channel] = clamp8((int) Math.round(Math.abs(signed[channel]) * 4.0));
                }
                double signedLuma = signed[0] * LR + signed[1] * LG + signed[2] * LB;
                lumaBias += signedLuma;
                boolean edge = x < width * 0.15 || x >= width * 0.85
                        || y < height * 0.15 || y >= height * 0.85;
                boolean center = x >= width * 0.30 && x < width * 0.70
                        && y >= height * 0.30 && y < height * 0.70;
                if (edge) {
                    edgeBias += signedLuma;
                    edgePixels++;
                }
                if (center) {
                    centerBias += signedLuma;
                    centerPixels++;
                }
                error.setRGB(x, y, heat[0] << 16 | heat[1] << 8 | heat[2]);
            }
        }
        ImageIO.write(error, "png", heatmap.toFile());
        double pixels = (double) width * height;
        double prevMae = prevAbs / (pixels * 3.0);
        double nextMae = nextAbs / (pixels * 3.0);
        double denominator = prevMae + nextMae;
        return new Metrics(
                generated.ordinal(), generated.sequence(), generated.periodMs(),
                prevMae, nextMae, denominator == 0.0 ? 0.0 : Math.abs(prevMae - nextMae) / denominator,
                midpointAbs[0] / pixels, midpointAbs[1] / pixels, midpointAbs[2] / pixels,
                lumaBias / pixels,
                edgeBias / Math.max(1L, edgePixels) - centerBias / Math.max(1L, centerPixels),
                heatmap);
    }

    private static void writeCsv(List<Metrics> metrics, Path output) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(output)) {
            writer.write("ordinal,sequence,period_ms,prev_mae,next_mae,clump,mid_mae_r,mid_mae_g,mid_mae_b,luma_bias,edge_minus_center_bias,heatmap\n");
            for (Metrics metric : metrics) {
                writer.write(String.format(Locale.ROOT,
                        "%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s%n",
                        metric.ordinal(), metric.sequence(), metric.periodMs(),
                        metric.prevMae(), metric.nextMae(), metric.clump(),
                        metric.midMaeR(), metric.midMaeG(), metric.midMaeB(),
                        metric.lumaBias(), metric.edgeMinusCenterBias(),
                        output.getParent().relativize(metric.heatmap()).toString().replace('\\', '/')));
            }
        }
    }

    private static void printSummary(List<Metrics> metrics, Path directory) {
        System.out.printf(Locale.ROOT, "capture: %s%n", directory);
        System.out.printf(Locale.ROOT, "triples: %d%n", metrics.size());
        System.out.printf(Locale.ROOT, "median edge-minus-center luma bias: %+.3f levels%n",
                median(metrics.stream().map(Metrics::edgeMinusCenterBias).toList()));
        System.out.printf(Locale.ROOT, "median global luma bias: %+.3f levels%n",
                median(metrics.stream().map(Metrics::lumaBias).toList()));
        System.out.printf(Locale.ROOT, "median temporal clump: %.4f%n",
                median(metrics.stream().map(Metrics::clump).toList()));
        System.out.printf(Locale.ROOT, "median midpoint MAE RGB: %.3f / %.3f / %.3f levels%n",
                median(metrics.stream().map(Metrics::midMaeR).toList()),
                median(metrics.stream().map(Metrics::midMaeG).toList()),
                median(metrics.stream().map(Metrics::midMaeB).toList()));
        System.out.printf(Locale.ROOT, "details: %s%n", directory.resolve("analysis.csv"));
    }

    private static double median(List<Double> values) {
        List<Double> sorted = new ArrayList<>(values);
        sorted.sort(Double::compareTo);
        int middle = sorted.size() / 2;
        return sorted.size() % 2 == 0
                ? (sorted.get(middle - 1) + sorted.get(middle)) * 0.5
                : sorted.get(middle);
    }

    private static int[] rgb(int argb) {
        return new int[]{(argb >>> 16) & 0xff, (argb >>> 8) & 0xff, argb & 0xff};
    }

    private static int clamp8(int value) {
        return Math.max(0, Math.min(255, value));
    }
}
