-- Local replacement of GTA SA ped 271 (Ryder).
local txd, dff
addEventHandler('onClientResourceStart', resourceRoot, function()
    txd = engineLoadTXD('ryder.txd')
    if not txd or not engineImportTXD(txd, 271) then
        outputDebugString('[Real Madrid ID271] Unable to import ryder.txd', 1)
        return
    end
    dff = engineLoadDFF('ryder.dff', 0)
    if not dff or not engineReplaceModel(dff, 271) then
        outputDebugString('[Real Madrid ID271] Unable to replace model 271', 1)
    end
end)
addEventHandler('onClientResourceStop', resourceRoot, function()
    engineRestoreModel(271)
end)
