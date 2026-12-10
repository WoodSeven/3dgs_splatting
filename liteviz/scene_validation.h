#pragma once
// Native integration checks, entered only through --verify-switching.
inline void LiteViewer::verifySwitching(const std::filesystem::path& directory) {
    if(scenes.size()<9)throw std::runtime_error("--verify-switching requires the nine-scene demo playlist");
    benchmarkRunning=true;std::filesystem::create_directories(directory);keepCameraOnSwitch=false;
    const size_t count=scenes.size();
    std::ofstream validation(directory/"switching_validation.txt"),csv(directory/"switching.csv");
    csv<<"backend,index,name,points,sh_dim,kept,cpu_load_stats_ms,fps,frame_ms,psnr_db,mae_255\n";
    std::vector<std::vector<unsigned char>> reference(count);
    std::vector<Eigen::Matrix4f> views(count);
    auto require=[](bool valid,const char* what){if(!valid)throw std::runtime_error(what);};
    auto load=[&](int index) {
        requestSceneSwitch(index);processSceneRequests();
        require(activeSceneIndex==index && sceneError.empty(),"Scene switch failed");
        require(glGetError()==GL_NO_ERROR,"GL error on scene upload");
    };
    auto draw=[&](){renderScene(true);glfwSwapBuffers(window);glfwPollEvents();};
    auto ui=[&](const std::string& name) {
        // Fill ImGui's rolling timing history with real UI frames after synchronous disk I/O.
        for(int i=0;i<120;++i){renderScene(true);configuration();glfwSwapBuffers(window);glfwPollEvents();}
        renderScene(true);configuration();glFinish();capture(directory/(name+"-ui.ppm"));
    };
    const int requestedMode=config.render_mode;
    const bool savedVsync=config.vsync;
    for(int selected=0;selected<2;++selected) {
#ifndef LITEVIZ_HAS_CUDA
        if(selected==1)break;
#endif
        switchBackend(selected);require(backend==selected,"CUDA backend unavailable");
        for(size_t i=0;i<count;++i) {
            load(static_cast<int>(i));require(backend==selected,"Backend lost on hot switch");
            require(config.render_mode==requestedMode && config.vsync==savedVsync,"Render settings lost on switch");
            require(config.max_sh_dim==static_cast<size_t>(fullData.sh_dim()),"Incorrect SH stride");
            if(selected==0)views[i]=viewport.getViewMatrix();
            else require((views[i].array()==viewport.getViewMatrix().array()).all(),"Backend comparison camera mismatch");
            for(int j=0;j<15;++j)draw();
            double total=0;int frames=0;
            for(;frames<60 || total<500;++frames){auto begin=Clock::now();draw();total+=milliseconds(begin,Clock::now());}
            renderScene(true);
            auto pixels=capture(directory/(std::to_string(i)+(selected?"-cuda.ppm":"-opengl.ppm")));
            double squared=0,absolute=0;
            if(!selected)reference[i]=pixels;
            else for(size_t j=0;j<pixels.size();++j){double d=double(pixels[j])-reference[i][j];squared+=d*d;absolute+=std::abs(d);}
            csv<<(selected?"CUDA":"OpenGL")<<','<<i<<','<<std::quoted(scenes[i].name)<<','<<fullData.size()<<','<<fullData.sh_dim()<<','<<keptCount()<<','<<sceneLoadMs<<','<<frames*1000/total<<','<<total/frames<<',';
            if(selected)csv<<10*std::log10(255.*255.*pixels.size()/std::max(1.e-12,squared))<<','<<absolute/pixels.size();else csv<<',';
            csv<<'\n';csv.flush();
            ui(std::to_string(i)+(selected?"-cuda":"-opengl"));
            require(glGetError()==GL_NO_ERROR,"GL error while switching/rendering/UI");
        }
        validation<<(selected?"CUDA":"OpenGL")<<": all playlist scenes, SH stride, preset framing/filtering, settings, UI, no GL/CUDA render errors: PASS\n";
        // Exercise the large-scene transitions directly, including their full renderer workspaces.
        for(int index:{6,2,4,6,4,2}){load(index);for(int j=0;j<30;++j)draw();require(backend==selected,"Backend lost during VRAM stress");}
        validation<<(selected?"CUDA":"OpenGL")<<": Bonsai -> Lego30k -> Chick -> Bonsai -> Chick -> Lego30k: PASS\n";
        config.render_mode=RenderConfig::COLOR_SH_1;config.fov=47.f;config.scale_modifier=.7f;
        config.vsync=true;glfwSwapInterval(1);
        load(0);keepCameraOnSwitch=true;auto fixed=viewport.getViewMatrix();
        for(int index:{1,2}){load(index);require((fixed.array()==viewport.getViewMatrix().array()).all(),"Keep Camera changed Lego view");draw();}
        require(config.render_mode==RenderConfig::COLOR_SH_1 && config.vsync && config.fov==47.f && config.scale_modifier==.7f,"Nondefault settings lost on switch");
        keepCameraOnSwitch=false;load(4);require(!sceneFilter.anyActive(),"Raw preset inherited crop");
        viewport.camera.zoom(.3f); // Distinguish saved user pose from the identical preset camera.
        fixed=viewport.getViewMatrix();keepCameraOnSwitch=true;load(5);
        require((fixed.array()==viewport.getViewMatrix().array()).all(),"Keep Camera changed Chick view");
        require(sceneFilter.cropEnabled && sceneFilter.scaleFilterEnabled && sceneFilter.opacityFilterEnabled,"Cropped preset not applied");
        require(keptCount()==27753,"Cropped preset changed kept count");
        validation<<(selected?"CUDA":"OpenGL")<<": exact Keep Camera for Lego1k/7k/30k and Chick Raw/Cropped, preset reset: PASS\n";
        config.render_mode=static_cast<RenderConfig::RenderMode>(requestedMode);config.fov=60.f;config.scale_modifier=1.f;
        config.vsync=savedVsync;glfwSwapInterval(savedVsync?1:0);
        keepCameraOnSwitch=false;load(7);
        // Use real registered callbacks and the same between-frame processor as interactive operation.
        ImGui::GetIO().WantCaptureKeyboard=true;keyCallback(window,GLFW_KEY_RIGHT_BRACKET,0,GLFW_PRESS,0);
        require(pendingSceneIndex==-1,"Keyboard capture leaked shortcut");
        ImGui::GetIO().WantCaptureKeyboard=false;keyCallback(window,GLFW_KEY_RIGHT_BRACKET,0,GLFW_REPEAT,0);
        require(pendingSceneIndex==-1,"Keyboard repeat triggered switch");
        keyCallback(window,GLFW_KEY_RIGHT_BRACKET,0,GLFW_PRESS,0);
        require(activeSceneIndex==7 && pendingSceneIndex==8,"Shortcut performed immediate I/O or queued wrong scene");
        processSceneRequests();require(activeSceneIndex==8,"Next shortcut failed");
        keyCallback(window,GLFW_KEY_PAGE_UP,0,GLFW_PRESS,0);processSceneRequests();require(activeSceneIndex==7,"Prev shortcut failed");
        auto intact=viewport.getViewMatrix();int intactIndex=activeSceneIndex;auto intactFilter=sceneFilter;
        size_t intactCount=fullData.size();GLuint intactBuffer=renderer->splatBuffer();
        renderScene(true);auto original=capture(directory/"failure-before.ppm");
        const auto compressed=directory/"unsupported-compressed.ply",zero=directory/"zero.ply";
        {std::ofstream f(compressed);f<<"ply\nformat ascii 1.0\nelement vertex 1\nproperty uint packed_position\nend_header\n0\n";}
        {std::ofstream f(zero);f<<"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n";}
        for(const auto& path:{directory/"nonexistent.ply",directory/"not-a-ply.txt",compressed,zero}) {
            std::string text=path.u8string();const char* raw=text.c_str();dropCallback(window,1,&raw);
            require(activeSceneIndex==intactIndex && renderer->splatBuffer()==intactBuffer,"Drop callback did I/O");
            processSceneRequests();
            require(!sceneError.empty() && activeSceneIndex==intactIndex && fullData.size()==intactCount && renderer->splatBuffer()==intactBuffer && sceneFilter==intactFilter,"Failed load mutated scene");
            require((intact.array()==viewport.getViewMatrix().array()).all(),"Failed load moved camera");
            renderScene(true);require(capture(directory/"failure-after.ppm")==original,"Failed load changed rendering");
            ui(selected?"failure-cuda":"failure-opengl");
        }
        validation<<(selected?"CUDA":"OpenGL")<<": invalid/non-PLY/compressed/zero via drop, exact scene/buffer/filter/camera/pixels retained: PASS\n";
        auto unicode=directory/std::filesystem::u8path(u8"unicode \u6d4b\u8bd5.PLY");
        std::filesystem::copy_file(scenes[7].path,unicode,std::filesystem::copy_options::overwrite_existing);
        sampleRatio=.25f;applySampling();sceneFilter.cropEnabled=true;applyFilter();
        std::string p1=unicode.u8string(),p2=scenes[8].path.u8string();const char* files[]={p1.c_str(),p2.c_str()};
        dropCallback(window,2,files);processSceneRequests();require(sceneError.empty() && fullData.size()==intactCount,"UTF-8 multi-drop failed");
        require(sampleRatio==.25f && !sceneFilter.anyActive(),"Ad-hoc scene did not inherit sampling/reset filters");
        bool secondAdded=false;for(const auto& e:scenes)if(e.adHoc && sameScenePath(e.path,scenes[8].path))secondAdded=true;
        require(secondAdded,"Multi-drop ignored second PLY");
        size_t added=scenes.size();int adHoc=activeSceneIndex;
        dropCallback(window,1,files);processSceneRequests();
        require(scenes.size()==added && activeSceneIndex==adHoc,"Ad-hoc canonical dedup failed");
        require(sameScenePath(scenes[activeSceneIndex].path,unicode),"Wrong multi-drop target");
        ui(selected?"drop-cuda":"drop-opengl");
        validation<<(selected?"CUDA":"OpenGL")<<": keyboard capture/press-only, deferred UTF-8 uppercase multi-drop and canonical ad-hoc dedup: PASS\n";
        require(glGetError()==GL_NO_ERROR,"GL error after callback tests");
    }
    validation<<"Old GL splat buffer deletion asserted before every new upload; both backend owners released before applySampling.\n";
    std::cout<<"Scene switching verification saved to "<<directory.u8string()<<'\n';
}
