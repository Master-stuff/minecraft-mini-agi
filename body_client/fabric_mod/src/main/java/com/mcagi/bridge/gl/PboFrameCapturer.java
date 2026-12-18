package com.mcagi.bridge.gl;

import com.mcagi.bridge.ipc.ShmSocketBridge;
import com.mojang.blaze3d.opengl.GlTexture;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.textures.GpuTexture;
import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL21;
import org.lwjgl.opengl.GL30;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Double-buffered PBO readback of 640x480 RGB + raw float32 depth from MC 1.21.11 RenderTarget.
 * Explicitly validates framebuffer completeness and restores GL_READ_BUFFER to avoid id=1286 spam.
 */
public class PboFrameCapturer {
    private static final int WIDTH = ShmSocketBridge.FRAME_WIDTH;
    private static final int HEIGHT = ShmSocketBridge.FRAME_HEIGHT;
    private static final long MIN_CAPTURE_INTERVAL_NS = 50_000_000L; // 20 Hz capture cap

    private final ShmSocketBridge ipc;
    private final int[] colorPbos = new int[2];
    private final int[] depthPbos = new int[2];
    private int fboId = 0;
    private int pboIndex = 0;
    private boolean initialized = false;
    private boolean hasPrimedFrame = false;
    private long lastCaptureNs = 0L;

    private final byte[] rgbBuffer = new byte[ShmSocketBridge.RGB_BYTES];
    private final byte[] depthBuffer = new byte[ShmSocketBridge.DEPTH_BYTES];

    public PboFrameCapturer(ShmSocketBridge ipc) {
        this.ipc = ipc;
    }

    private void ensureInit() {
        if (initialized) {
            return;
        }
        fboId = GL30.glGenFramebuffers();
        for (int i = 0; i < 2; i++) {
            colorPbos[i] = GL15.glGenBuffers();
            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, colorPbos[i]);
            GL15.glBufferData(GL21.GL_PIXEL_PACK_BUFFER, ShmSocketBridge.RGB_BYTES, GL15.GL_STREAM_READ);

            depthPbos[i] = GL15.glGenBuffers();
            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, depthPbos[i]);
            GL15.glBufferData(GL21.GL_PIXEL_PACK_BUFFER, ShmSocketBridge.DEPTH_BYTES, GL15.GL_STREAM_READ);
        }
        GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0);
        initialized = true;
    }

    public void captureIfDue(Minecraft mc) {
        long nowNs = System.nanoTime();
        if ((nowNs - lastCaptureNs) < MIN_CAPTURE_INTERVAL_NS) {
            return;
        }
        LocalPlayer player = mc.player;
        RenderTarget target = mc.getMainRenderTarget();
        if (mc.level == null || player == null || target == null) {
            return;
        }
        GpuTexture colorTex = target.getColorTexture();
        GpuTexture depthTex = target.getDepthTexture();
        if (!(colorTex instanceof GlTexture glColor) || !(depthTex instanceof GlTexture glDepth)) {
            return;
        }
        if (glColor.glId() <= 0 || glDepth.glId() <= 0) {
            return;
        }

        lastCaptureNs = nowNs;
        ensureInit();

        int prevReadFbo = GL11.glGetInteger(GL30.GL_READ_FRAMEBUFFER_BINDING);
        int prevReadBuf = GL11.glGetInteger(GL11.GL_READ_BUFFER);
        int prevPackBuf = GL11.glGetInteger(GL21.GL_PIXEL_PACK_BUFFER_BINDING);
        int prevPackAlign = GL11.glGetInteger(GL11.GL_PACK_ALIGNMENT);

        try {
            GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, fboId);
            GL30.glFramebufferTexture2D(
                GL30.GL_READ_FRAMEBUFFER,
                GL30.GL_COLOR_ATTACHMENT0,
                GL11.GL_TEXTURE_2D,
                glColor.glId(),
                0
            );
            GL30.glFramebufferTexture2D(
                GL30.GL_READ_FRAMEBUFFER,
                GL30.GL_DEPTH_ATTACHMENT,
                GL11.GL_TEXTURE_2D,
                glDepth.glId(),
                0
            );

            int fboStatus = GL30.glCheckFramebufferStatus(GL30.GL_READ_FRAMEBUFFER);
            if (fboStatus != GL30.GL_FRAMEBUFFER_COMPLETE) {
                return;
            }

            int writeIdx = pboIndex;
            int readIdx = 1 - pboIndex;

            GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 1);
            GL11.glReadBuffer(GL30.GL_COLOR_ATTACHMENT0);
            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, colorPbos[writeIdx]);
            GL11.glReadPixels(0, 0, WIDTH, HEIGHT, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, 0L);

            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, depthPbos[writeIdx]);
            GL11.glReadPixels(0, 0, WIDTH, HEIGHT, GL11.GL_DEPTH_COMPONENT, GL11.GL_FLOAT, 0L);

            if (hasPrimedFrame) {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, colorPbos[readIdx]);
                ByteBuffer mappedColor = GL15.glMapBuffer(GL21.GL_PIXEL_PACK_BUFFER, GL15.GL_READ_ONLY);
                if (mappedColor != null) {
                    flipRowsBottomUpToTopDown(mappedColor, rgbBuffer, WIDTH * 3, HEIGHT);
                    GL15.glUnmapBuffer(GL21.GL_PIXEL_PACK_BUFFER);
                }

                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, depthPbos[readIdx]);
                ByteBuffer mappedDepth = GL15.glMapBuffer(GL21.GL_PIXEL_PACK_BUFFER, GL15.GL_READ_ONLY);
                if (mappedDepth != null) {
                    mappedDepth.order(ByteOrder.LITTLE_ENDIAN);
                    flipRowsBottomUpToTopDown(mappedDepth, depthBuffer, WIDTH * 4, HEIGHT);
                    GL15.glUnmapBuffer(GL21.GL_PIXEL_PACK_BUFFER);
                }

                float rawFov = mc.options.fov().get().floatValue();
                float fovDeg = Math.max(30.0f, Math.min(110.0f, rawFov <= 1.0f ? 70.0f : rawFov));
                float farPlane = mc.options.renderDistance().get() * 16.0f * 4.0f;
                float nearPlane = 0.05f;

                ipc.writeFrameSlot(
                    nowNs,
                    (float) player.getX(),
                    (float) player.getEyeY(),
                    (float) player.getZ(),
                    player.getYRot(),
                    player.getXRot(),
                    fovDeg,
                    nearPlane,
                    farPlane,
                    player.getHealth(),
                    player.hurtTime,
                    mc.screen != null,
                    player.getInventory().getSelectedSlot(),
                    player.onGround(),
                    rgbBuffer,
                    depthBuffer
                );
            }

            hasPrimedFrame = true;
            pboIndex = readIdx;
        } finally {
            GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, prevPackAlign);
            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, prevPackBuf);
            GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, prevReadFbo);
            if (prevReadFbo == 0) {
                GL11.glReadBuffer(prevReadBuf == GL11.GL_NONE ? GL11.GL_BACK : prevReadBuf);
            } else {
                GL11.glReadBuffer(prevReadBuf == GL11.GL_NONE ? GL30.GL_COLOR_ATTACHMENT0 : prevReadBuf);
            }
        }
    }

    private static void flipRowsBottomUpToTopDown(ByteBuffer src, byte[] dst, int rowBytes, int height) {
        for (int row = 0; row < height; row++) {
            int srcOffset = (height - 1 - row) * rowBytes;
            int dstOffset = row * rowBytes;
            src.position(srcOffset);
            src.get(dst, dstOffset, rowBytes);
        }
    }
}
