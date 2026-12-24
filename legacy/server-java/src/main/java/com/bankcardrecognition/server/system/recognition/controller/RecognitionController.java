package com.bankcardrecognition.server.system.recognition.controller;

import com.bankcardrecognition.server.result.CodeMsg;
import com.bankcardrecognition.server.result.JsonResult;
import com.bankcardrecognition.server.system.recognition.service.RecognitionService;
import lombok.extern.slf4j.Slf4j;
import org.opencv.core.Mat;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.util.Map;

/**
 * @Author: lizhilong
 * @Description:
 * @Date: Created in 17:45 2019/5/7
 * @Modified By:
 */
@Slf4j
@RestController
public class RecognitionController {

    @Autowired
    private RecognitionService recognitionService;

    /**
     * 识别银行卡
     *
     * @param imageFile 上传的银行卡图片
     * @return JsonResult
     */
    @PostMapping(value = "/recognition")
    public JsonResult recognition(@RequestParam("file") MultipartFile imageFile) {
        if (imageFile == null || imageFile.isEmpty()) {
            return JsonResult.failure(CodeMsg.ModelCodeMsg.CONDITION);
        }
        String fileName = imageFile.getOriginalFilename();
        String suffix = (fileName != null && fileName.contains("."))
                ? fileName.substring(fileName.lastIndexOf("."))
                : ".jpg";
        File file = null;
        try {
            file = File.createTempFile("bankcard_" + System.currentTimeMillis(), suffix);
            imageFile.transferTo(file);

            Mat imageMat = recognitionService.convertFile2Mat(file);
            Mat correctMat = recognitionService.correctImage(imageMat);
            Map result = recognitionService.recognitionCharImg(correctMat);
            if (result == null) {
                return JsonResult.failure(CodeMsg.ModelCodeMsg.CONDITION);
            }
            return JsonResult.success(result);
        } catch (Exception e) {
            log.error("Bank card recognition failed", e);
        } finally {
            if (file != null && file.exists()) {
                file.delete();
            }
        }
        return JsonResult.failure(CodeMsg.ModelCodeMsg.CONDITION);
    }
}
